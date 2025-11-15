# kg_pipeline.py  —  End-to-end KG pipeline with OpenAI direct LLM call
# TSV -> triples -> Encounter composites -> subgraph -> event.json
# -> deterministic KG narrative -> LLM narrative (OpenAI direct).
#
# Setup:
#   pip install -r requirements.txt
#   (includes: franz-openrdf, pandas, openai, python-dotenv)
#
# Docker must be running for the triple store parts (REPO).
# We bypass AllegroGraph's LLM Playground and call OpenAI directly.
#
import os
import json
from datetime import datetime, timedelta
from collections import defaultdict

import pandas as pd
from dotenv import load_dotenv

# ---------- Load env ----------
load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")  # no default: must be set
OPENAI_MODEL   = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

AG_HOST = os.environ.get("AG_HOST", "localhost")
AG_PORT = int(os.environ.get("AG_PORT", "10035"))

# Defaults here are harmless placeholders; real creds live in .env
AG_USER     = os.environ.get("AG_USER", "test")
AG_PASSWORD = os.environ.get("AG_PASSWORD", "changeme")

REPO = os.environ.get("AG_REPO", "kgm1_dev1")


TSV_PATH = os.path.expanduser(os.environ.get("TSV_PATH", "~/Desktop/rawevents.tsv"))
OUT_DIR  = os.path.expanduser(os.environ.get("OUT_DIR",  "~/Desktop"))

COMBINE_OUTPUTS  = True
WRITE_INDIVIDUAL = os.environ.get("WRITE_INDIVIDUAL", "false").lower() == "true"

# ---------- OpenAI client (new SDK preferred) ----------
try:
    from openai import OpenAI  # new SDK
    _OPENAI_STYLE = "new"
except Exception:
    import openai  # legacy fallback
    _OPENAI_STYLE = "legacy"

# ---------- AllegroGraph client (optional import) ----------
try:
    from franz.openrdf.connect import ag_connect
    from franz.openrdf.vocabulary import RDF, XMLSchema
    from franz.openrdf.model import URI, Literal
    from franz.openrdf.model import Literal as AGLiteral, Value
except Exception:
    ag_connect = None  # will raise a clear error when used

    # Minimal stubs so the module imports even if franz-openrdf is missing.
    class _URI(str):
        pass

    class _RDF:
        TYPE = "rdf:type"

    class _XML:
        STRING = "xsd:string"
        BOOLEAN = "xsd:boolean"
        DOUBLE = "xsd:double"

    URI = _URI
    RDF = _RDF()
    XMLSchema = _XML()

    class _Literal(str):
        pass

    Literal = _Literal
    AGLiteral = _Literal
    Value = str

# =========================
# Ontology & helpers
# =========================
BASE = "http://example.org/kg#"
def U(s): return URI(BASE + s)

# Classes
Vessel    = U("Vessel")
RawEvent  = U("RawEvent")
Encounter = U("Encounter")
Zone      = U("Zone")
TimeBlock = U("TimeBlock")

# Predicates
vesselID       = U("vesselID")
vesselType     = U("vesselType")
flag           = U("flag")
lastPort       = U("lastPort")

recentBehavior = U("recentBehavior")
weatherOK      = U("weatherOK")
osint48h       = U("osint48h")
minSepNM       = U("minSepNM")
durationMin    = U("durationMin")

dayUTC         = U("dayUTC")
timeBlockUTC   = U("timeBlockUTC")
zoneName       = U("zoneName")
crossFlag      = U("crossFlag")
attention      = U("attentionRequired")
reason         = U("reason")

# Relations
involves       = U("INVOLVES")
within         = U("WITHIN")
occursDuring   = U("OCCURS_DURING")
forVessel      = U("forVessel")

# Heuristic class sets for attention rule
fishing_like = {
    "SmallTrawler", "Trawler", "SquidJigger",
    "Fishing", "SmallCraft", "Longliner"
}
support_like = {
    "ReeferCarrier", "Tanker", "LawEnforcement",
    "CoastGuard", "Patrol", "ServiceSupport"
}

# =========================
# Utils
# =========================
def lit(x, dtype=XMLSchema.STRING):
    """Helper to create a typed literal."""
    return Literal(str(x), datatype=dtype)

def vessel_uri(vessel_id): return U(f"vessel/{vessel_id}")
def raw_uri(rec_id):       return U(f"raw/{rec_id}")
def zone_uri(zone):        return U(f"zone/{zone}")
def tb_uri(day, block):    return U(f"timeblock/{day}/{block}")

def encounter_uri(day, block, zone, a, b):
    a_, b_ = sorted([a, b])
    return U(f"enc/{day}/{block}/{zone}/{a_}__{b_}")

def pick_col(df, *candidates, required=False, default=None):
    """Return the first matching column name in df.columns from candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f"Missing required column; tried: {candidates}")
    return default

def _first_lit(obj):
    if obj is None:
        return None
    # Try to use AllegroGraph literal API if available
    try:
        return obj.getLabel()
    except AttributeError:
        # Fallback for non-AGLiteral objects
        return str(obj)


def _obj_of(conn, s, p):
    """Get first object literal of (s, p, ?) as string (or None)."""
    for st in conn.getStatements(s, p, None, None):
        return _first_lit(st.getObject())
    return None

def _bool_of(conn, s, p):
    v = _obj_of(conn, s, p)
    if v is None:
        return False
    return str(v).lower() in ("true", "1", "yes", "y")

def _float_of(conn, s, p):
    v = _obj_of(conn, s, p)
    try:
        return float(v) if v is not None else None
    except Exception:
        return None

def _uri_for_zone(conn, s):
    for st in conn.getStatements(s, within, None, None):
        return st.getObject()
    return None

def _uri_for_tb(conn, s):
    for st in conn.getStatements(s, occursDuring, None, None):
        return st.getObject()
    return None

def _vessel_uri_of(conn, raw_evt):
    for st in conn.getStatements(raw_evt, forVessel, None, None):
        return st.getObject()
    return None

def _lit_on_node(conn, node, pred):
    return _obj_of(conn, node, pred)

def _group_key(conn, raw_evt):
    tb = _uri_for_tb(conn, raw_evt)
    z  = _uri_for_zone(conn, raw_evt)
    day = _lit_on_node(conn, tb, dayUTC) if tb else None
    block = _lit_on_node(conn, tb, timeBlockUTC) if tb else None
    zone_label = _lit_on_node(conn, z, zoneName) if z else None
    return day, block, zone_label, z, tb

# =========================
# Connectors
# =========================
def connect_repo(name: str):
    if ag_connect is None:
        raise RuntimeError(
            "AllegroGraph client (franz-openrdf) is not available.\n"
            "Install it in this environment or run this script inside the "
            "AllegroGraph client container."
        )
    return ag_connect(
        name,
        host=AG_HOST,
        port=AG_PORT,
        user=AG_USER,
        password=AG_PASSWORD,
        create=True,
    )

# =========================
# TSV -> triples
# =========================
def load_raw_tsv(conn, path):
    df = pd.read_csv(path, sep="\t")

    c_record   = pick_col(df, "RecordID", "RawID", "EventID", required=True)
    c_vessel   = pick_col(df, "VesselID", "Vessel", "ShipID", required=True)
    c_type     = pick_col(df, "VesselType", "Type", "ShipType", required=True)
    c_flag     = pick_col(df, "Flag", "FlagCode", "Country", required=True)
    c_lastport = pick_col(df, "LastPort", "Last_Port", "PrevPort")
    c_beh      = pick_col(df, "RecentBehavior", "Behavior", "Recent_Behavior")
    c_wok      = pick_col(df, "WeatherOK", "Weather", "Weather_OK")
    c_osint    = pick_col(df, "OSINT48h", "OSINT_48h", "OSINT")
    c_zone     = pick_col(df, "Zone", "Area", "Region", required=True)
    c_day      = pick_col(df, "DayUTC", "Day", "DateUTC", required=True)
    c_block    = pick_col(df, "TimeBlockUTC", "TimeBlock", "BlockUTC", required=True)
    c_minsep   = pick_col(df, "MinSepNM", "MinSep", "Min_Sep")
    c_duration = pick_col(df, "DurationMin", "Duration", "DurMin", "Dur")

    with conn:
        for _, r in df.iterrows():
            v = vessel_uri(r[c_vessel])
            z = zone_uri(r[c_zone])
            tb = tb_uri(r[c_day], r[c_block])
            e = raw_uri(r[c_record])

            # Vessel
            conn.add(v, RDF.TYPE, Vessel)
            conn.add(v, vesselID,   lit(r[c_vessel]))
            conn.add(v, vesselType, lit(r[c_type]))
            conn.add(v, flag,       lit(r[c_flag]))
            if c_lastport and pd.notna(r.get(c_lastport)):
                conn.add(v, lastPort, lit(r[c_lastport]))

            # Zone & TimeBlock
            conn.add(z,  RDF.TYPE, Zone)
            conn.add(z,  zoneName,     lit(r[c_zone]))
            conn.add(tb, RDF.TYPE, TimeBlock)
            conn.add(tb, dayUTC,       lit(r[c_day]))
            conn.add(tb, timeBlockUTC, lit(r[c_block]))

            # RawEvent
            conn.add(e, RDF.TYPE, RawEvent)
            conn.add(e, forVessel,     v)
            conn.add(e, within,        z)
            conn.add(e, occursDuring,  tb)

            if c_beh and pd.notna(r.get(c_beh)):
                conn.add(e, recentBehavior, lit(r[c_beh]))

            def yn(val):
                if pd.isna(val):
                    return None
                s = str(val).strip().upper()
                if s in {"Y", "YES", "TRUE", "1"}:
                    return True
                if s in {"N", "NO", "FALSE", "0"}:
                    return False
                return None

            wv = yn(r.get(c_wok))   if c_wok   else None
            ov = yn(r.get(c_osint)) if c_osint else None
            if wv is not None:
                conn.add(e, weatherOK, Literal(wv, datatype=XMLSchema.BOOLEAN))
            if ov is not None:
                conn.add(e, osint48h,  Literal(ov, datatype=XMLSchema.BOOLEAN))

            if c_minsep   and pd.notna(r.get(c_minsep)):
                conn.add(e, minSepNM,    Literal(float(r[c_minsep]),   datatype=XMLSchema.DOUBLE))
            if c_duration and pd.notna(r.get(c_duration)):
                conn.add(e, durationMin, Literal(float(r[c_duration]), datatype=XMLSchema.DOUBLE))

# =========================
# Materialize Encounters (strict attention rule)
# =========================
def materialize_encounters(conn):
    events = []
    for st in conn.getStatements(None, RDF.TYPE, RawEvent, None):
        e = st.getSubject()
        v_uri = _vessel_uri_of(conn, e)
        z_uri = _uri_for_zone(conn, e)
        tb_uri_ = _uri_for_tb(conn, e)
        day, block, zone_label, _, _ = _group_key(conn, e)

        events.append({
            "raw": e,
            "v": v_uri,
            "vid": _obj_of(conn, v_uri, vesselID),
            "vtype": _obj_of(conn, v_uri, vesselType),
            "flag": _obj_of(conn, v_uri, flag),
            "beh":  _obj_of(conn, e, recentBehavior),
            "wok":  _bool_of(conn, e, weatherOK),
            "os":   _bool_of(conn, e, osint48h),
            "day": day, "block": block, "zone": zone_label,
            "z_uri": z_uri, "tb_uri": tb_uri_,
            "minsep": _float_of(conn, e, minSepNM),
            "dur":    _float_of(conn, e, durationMin),
        })

    groups = defaultdict(list)
    for r in events:
        groups[(r["day"], r["block"], r["zone"])].append(r)

    with conn:
        for (day, block, zone), lst in groups.items():
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    A, B = lst[i], lst[j]
                    if A["vid"] == B["vid"]:
                        continue

                    minsep   = None if (A["minsep"] is None or B["minsep"] is None) else min(A["minsep"], B["minsep"])
                    duration = None if (A["dur"]    is None or B["dur"]    is None) else min(A["dur"],    B["dur"])

                    xflag        = (A["flag"] != B["flag"])
                    pair_match   = (
                        (A["vtype"] in fishing_like and B["vtype"] in support_like) or
                        (B["vtype"] in fishing_like and A["vtype"] in support_like)
                    )
                    right_zone   = any(k in (zone or "") for k in ["EEZ", "HighSeas", "RFMO"])
                    both_osint   = (A["os"] and B["os"])
                    good_weather = (A["wok"] and B["wok"])
                    near_enough  = (minsep   is not None and minsep   <= 1.0)
                    long_enough  = (duration is not None and duration >= 15)

                    reasons = []
                    if xflag and pair_match and right_zone:
                        reasons.append("Cross-flag fishing–support encounter")
                    if both_osint:
                        reasons.append("OSINT corroboration (≤48h)")
                    if good_weather:
                        reasons.append("Favorable conditions for at-sea ops")
                    if long_enough and near_enough:
                        reasons.append(f"Persistent proximity: {int(duration)} min @ {minsep:.1f} nm")

                    attn = (
                        xflag and pair_match and right_zone and
                        both_osint and good_weather and
                        long_enough and near_enough
                    )

                    euri = encounter_uri(day or "NA", block or "NA", zone or "NA", A["vid"], B["vid"])
                    conn.add(euri, RDF.TYPE, Encounter)
                    if day:
                        conn.add(euri, dayUTC,       Literal(day,   datatype=XMLSchema.STRING))
                    if block:
                        conn.add(euri, timeBlockUTC, Literal(block, datatype=XMLSchema.STRING))
                    if A["z_uri"]:
                        conn.add(euri, within,       A["z_uri"])
                    if A["tb_uri"]:
                        conn.add(euri, occursDuring, A["tb_uri"])
                    conn.add(euri, involves, A["v"])
                    conn.add(euri, involves, B["v"])
                    if minsep is not None:
                        conn.add(euri, minSepNM,    Literal(minsep,   datatype=XMLSchema.DOUBLE))
                    if duration is not None:
                        conn.add(euri, durationMin, Literal(duration, datatype=XMLSchema.DOUBLE))
                    conn.add(euri, crossFlag, Literal(xflag, datatype=XMLSchema.BOOLEAN))
                    conn.add(euri, attention, Literal(attn,  datatype=XMLSchema.BOOLEAN))
                    for rtxt in reasons:
                        conn.add(euri, reason, Literal(rtxt, datatype=XMLSchema.STRING))

# =========================
# Subgraph + normalized event.json
# =========================
def _find_row_event_for(conn, enc_uri, vessel_node):
    z_node = None
    tb_node = None
    for st in conn.getStatements(enc_uri, within, None, None):
        z_node = st.getObject()
        break
    for st in conn.getStatements(enc_uri, occursDuring, None, None):
        tb_node = st.getObject()
        break
    if z_node is None or tb_node is None:
        return None
    for st in conn.getStatements(None, forVessel, vessel_node, None):
        e = st.getSubject()
        has_zone = any(True for _ in conn.getStatements(e, within, z_node, None))
        has_tb   = any(True for _ in conn.getStatements(e, occursDuring, tb_node, None))
        if has_zone and has_tb:
            return e
    return None

def get_encounter_subgraph(conn, enc_uri_str):
    e = URI(enc_uri_str)
    day   = _obj_of(conn, e, dayUTC)
    block = _obj_of(conn, e, timeBlockUTC)

    z_node = None
    for st in conn.getStatements(e, within, None, None):
        z_node = st.getObject()
        break
    zone_label = _obj_of(conn, z_node, zoneName) if z_node else None

    minsep = _float_of(conn, e, minSepNM)
    dur    = _float_of(conn, e, durationMin)
    xflag  = _bool_of(conn, e, crossFlag)
    attn   = _bool_of(conn, e, attention)
    reasons = [_first_lit(st.getObject()) for st in conn.getStatements(e, reason, None, None)]

    vessels = [st.getObject() for st in conn.getStatements(e, involves, None, None)]
    if len(vessels) < 2:
        return None
    va, vb = vessels[0], vessels[1]

    ea = _find_row_event_for(conn, e, va)
    eb = _find_row_event_for(conn, e, vb)

    def vessel_props(vnode, evnode):
        return {
            "VesselID": _obj_of(conn, vnode, vesselID),
            "Type":     _obj_of(conn, vnode, vesselType),
            "Flag":     _obj_of(conn, vnode, flag),
            "LastPort": _obj_of(conn, vnode, lastPort),
            "RecentBehavior": _obj_of(conn, evnode, recentBehavior) if evnode else None,
            "WeatherOK": _bool_of(conn, evnode, weatherOK) if evnode else None,
            "OSINT48h":  _bool_of(conn, evnode, osint48h)  if evnode else None,
        }

    va_p = vessel_props(va, ea)
    vb_p = vessel_props(vb, eb)

    enc_id = f"encounter::{day}::{block}::{zone_label}::{va_p['VesselID']}::{vb_p['VesselID']}"
    va_id = f"vessel::{va_p['VesselID']}"
    vb_id = f"vessel::{vb_p['VesselID']}"
    zone_node_id = f"zone::{zone_label}"
    tb_node_id   = f"timeblock::{day}::{block}"

    nodes = [
        {"id": enc_id, "type": "Encounter", "props": {
            "DayUTC": day, "TimeBlockUTC": block, "Zone": zone_label,
            "MinSepNM": minsep, "DurationMin": dur,
            "CrossFlag": xflag, "AttentionRequired": attn,
            "Reasons": reasons
        }},
        {"id": va_id, "type": "Vessel", "props": va_p},
        {"id": vb_id, "type": "Vessel", "props": vb_p},
        {"id": zone_node_id, "type": "Zone", "props": {"name": zone_label}},
        {"id": tb_node_id,   "type": "TimeBlockUTC",
         "props": {"DayUTC": day, "TimeBlockUTC": block}},
    ]
    edges = [
        {"src": va_id, "rel": "ENCOUNTERED_WITH", "dst": vb_id,
         "props": {"MinSepNM": minsep, "DurationMin": dur}},
        {"src": enc_id, "rel": "INVOLVES",       "dst": va_id,       "props": {}},
        {"src": enc_id, "rel": "INVOLVES",       "dst": vb_id,       "props": {}},
        {"src": enc_id, "rel": "WITHIN",         "dst": zone_node_id, "props": {}},
        {"src": enc_id, "rel": "OCCURS_DURING",  "dst": tb_node_id,   "props": {}},
    ]
    return {"nodes": nodes, "edges": edges}

def _parse_block_centered_interval(day: str, block: str, duration_min: int):
    if not (day and block and "-" in block):
        raise ValueError(f"Bad day/block: day={day}, block={block}")
    s_hm, e_hm = block.replace("Z", "").split("-")
    s_block = datetime.strptime(day + " " + s_hm, "%Y-%m-%d %H%M")
    e_block = datetime.strptime(day + " " + e_hm, "%Y-%m-%d %H%M")
    mid = s_block + (e_block - s_block) / 2
    start = (mid - timedelta(minutes=duration_min / 2)).replace(second=0, microsecond=0)
    end = start + timedelta(minutes=duration_min)
    return start, end

def subgraph_to_event(subgraph: dict) -> dict:
    if not isinstance(subgraph, dict) or "nodes" not in subgraph:
        raise ValueError("subgraph_to_event: bad input (missing 'nodes').")

    nodes = subgraph["nodes"]
    enc = next((n for n in nodes if n.get("type") == "Encounter"), None)
    if enc is None:
        raise ValueError("No Encounter node in subgraph.")
    eprops = enc.get("props", {})

    day   = eprops.get("DayUTC")
    block = eprops.get("TimeBlockUTC")
    zone  = eprops.get("Zone")
    minsep = eprops.get("MinSepNM")
    dur    = eprops.get("DurationMin")
    cross  = bool(eprops.get("CrossFlag"))
    attn   = bool(eprops.get("AttentionRequired"))
    reasons = eprops.get("Reasons", [])

    if dur is None:
        raise ValueError("Encounter missing DurationMin.")
    try:
        dur = int(dur)
    except Exception:
        dur = int(float(dur))

    start_dt, end_dt = _parse_block_centered_interval(day, block, dur)

    vessels = [n for n in nodes if n.get("type") == "Vessel"]
    if len(vessels) < 2:
        raise ValueError("Expected two Vessel nodes.")

    a = vessels[0].get("props", {})
    b = vessels[1].get("props", {})

    weather_ok = bool(a.get("WeatherOK")) and bool(b.get("WeatherOK"))
    osint_ok   = bool(a.get("OSINT48h")) and bool(b.get("OSINT48h"))

    event = {
        "@type": ["Event", "BehaviorEvent", "EncounterEvent"],
        "eventType": "Encounter",
        "eventId": f"encounter-{day}-{a.get('VesselID')}--{b.get('VesselID')}",
        "startTime": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endTime":   end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "location": zone,
        "minSeparation_nm": float(minsep) if minsep is not None else None,
        "coLocationDuration_min": dur,
        "sameEEZ": True,
        "participants": [
            {"mmsi": a.get("VesselID"), "flag": a.get("Flag"), "vesselType": a.get("Type")},
            {"mmsi": b.get("VesselID"), "flag": b.get("Flag"), "vesselType": b.get("Type")}
        ],
        "weatherOk": weather_ok,
        "osintCorroborationHours": 48 if osint_ok else None,
        "validatedBy": "RULE:EncounterStrictV1",
        "meetsAttentionRule": attn,
        "explainedBy": "; ".join(reasons)[:240] if reasons else None,
        "crossFlag": cross
    }
    return event

# =========================
# Deterministic KG-aware narrative + verifier
# =========================
def render_narrative_kg(ev: dict, schema_terms: dict | None = None, style: str = "full") -> str:
    A, B = ev["participants"]
    day = ev["startTime"][:10]
    tspan = f"{ev['startTime'][-9:-1]}–{ev['endTime'][-9:-1]}Z"
    zone = ev["location"]
    minsep = ev["minSeparation_nm"]
    dur    = ev["coLocationDuration_min"]
    cross  = (A.get("flag") != B.get("flag"))
    weather_ok = ev.get("weatherOk", False)
    osint_ok   = ev.get("osintCorroborationHours") is not None
    meets      = ev.get("meetsAttentionRule", False)

    cls_Event     = schema_terms.get("Event", "Event") if schema_terms else "Event"
    cls_Behavior  = schema_terms.get("Behavior Event", "Behavior Event") if schema_terms else "Behavior Event"
    cls_Encounter = schema_terms.get("Encounter Event", "Encounter Event") if schema_terms else "Encounter Event"
    cls_Zone      = schema_terms.get("Zone", "Zone") if schema_terms else "Zone"
    prop_minSep   = schema_terms.get("minSeparation_nm", "minSeparation_nm") if schema_terms else "minSeparation_nm"
    prop_duration = schema_terms.get("coLocationDuration_min", "coLocationDuration_min") if schema_terms else "coLocationDuration_min"
    prop_weather  = schema_terms.get("weatherOk", "weatherOk") if schema_terms else "weatherOk"
    prop_osint    = schema_terms.get("osintCorroborationHours", "osintCorroborationHours") if schema_terms else "osintCorroborationHours"
    prop_cross    = schema_terms.get("crossFlag", "crossFlag") if schema_terms else "crossFlag"

    if style == "brief":
        return (
            f"{cls_Encounter} in {cls_Zone} “{zone}” on {day} ({tspan}). "
            f"{A['mmsi']} ({A['flag']}, {A['vesselType']}) ↔ {B['mmsi']} ({B['flag']}, {B['vesselType']}), "
            f"{prop_duration}={dur} min, {prop_minSep}={minsep} nm, {prop_cross}={str(cross).lower()}, "
            f"{prop_weather}={str(weather_ok).lower()}, {prop_osint}={ev.get('osintCorroborationHours')}. "
            f"Attention rule: {'meets' if meets else 'partially meets'}. (Validated by {ev['validatedBy']})."
        )

    parts = []
    parts.append(
        f"# Explanation (KG-aware)\n"
        f"**Type**: {cls_Event} → {cls_Behavior} → **{cls_Encounter}**\n"
        f"**When/Where**: {day}, {tspan}; {cls_Zone}: **{zone}**\n"
        f"**Participants**: "
        f"{A['mmsi']} ({A['flag']}, {A['vesselType']}) and "
        f"{B['mmsi']} ({B['flag']}, {B['vesselType']})\n"
    )
    parts.append(
        f"## Why this was flagged (maps to attention criteria)\n"
        f"- Cross-flag pairing: **{str(cross).upper()}**.\n"
        f"- Proximity persistence: **{prop_duration}={dur} min**, **{prop_minSep}={minsep} nm**.\n"
        f"- Waters of interest: **{zone}**.\n"
        f"- Operational feasibility: **{prop_weather}={str(weather_ok)}**.\n"
        f"- Context corroboration: **{prop_osint}={ev.get('osintCorroborationHours')}**.\n"
        f"**Attention rule verdict**: This event **{'meets' if meets else 'partially meets'}** the strict attention rule."
    )
    parts.append(
        "## Evidence pulled from the Knowledge Graph\n"
        f"- `{cls_Encounter}.{prop_duration}` = **{dur}**; `{cls_Encounter}.{prop_minSep}` = **{minsep}**.\n"
        f"- `Vessel Identity.flag` = **{A['flag']} / {B['flag']}**; `Vessel Type` = **{A['vesselType']} / {B['vesselType']}**.\n"
        f"- `Event.location → {cls_Zone}` = **{zone}**; `validatedBy` = **{ev['validatedBy']}**.\n"
    )
    parts.append(
        "## Caveats & next checks\n"
        "- AIS proximity alone does not prove transfer; spoofing or coincidental routing is possible.\n"
        "- Check repeated pairings in last 30–60 days; intersect with RFMO closures/seasonal bans.\n"
        "- Pull OSINT snippets from provenance for human review.\n"
    )
    return "\n".join(parts)

def verify_narrative_strict(ev: dict, text: str) -> pd.DataFrame:
    rows = []
    s = datetime.strptime(ev["startTime"], "%Y-%m-%dT%H:%M:%SZ")
    e = datetime.strptime(ev["endTime"],   "%Y-%m-%dT%H:%M:%SZ")
    rows.append(("start < end", "PASS" if s < e else "FAIL"))

    # Check that narrative window is compatible with coLocationDuration_min ±5 minutes
    dur_ev = ev["coLocationDuration_min"]
    dur_text = (e - s).total_seconds() / 60.0
    rows.append(("duration≈window (±5m)", "PASS" if abs(dur_text - dur_ev) <= 5 else "NOTE"))

    rows.append(("minSep in (0,10]", "PASS" if 0 < ev["minSeparation_nm"] <= 10 else "FAIL"))

    A, B = ev["participants"]
    rows += [
        ("mentions vessel A", "PASS" if A["mmsi"] in text else "FAIL"),
        ("mentions vessel B", "PASS" if B["mmsi"] in text else "FAIL"),
        ("mentions zone",     "PASS" if ev["location"] in text else "FAIL"),
        ("mentions validator","PASS" if ev["validatedBy"] in text else "FAIL"),
    ]

    must_terms = ["Explanation (KG-aware)", "Why this was flagged", "Evidence pulled"]
    for term in must_terms:
        rows.append((f"has section: {term}", "PASS" if term in text else "FAIL"))

    crit_hits = sum(int(k in text) for k in [
        "Cross-flag", "Proximity persistence", "Waters of interest",
        "Operational feasibility", "Context corroboration"
    ])
    rows.append((">=3 attention criteria mentioned", "PASS" if crit_hits >= 3 else "FAIL"))

    claim = ("**meets**" in text) if ev.get("meetsAttentionRule") else ("partially meets" in text)
    rows.append(("rule claim consistent", "PASS" if claim else "FAIL"))

    return pd.DataFrame(rows, columns=["Check", "Result"])

# =========================
# LLM: OpenAI direct (bypass AllegroGraph Playground)
# =========================
def _build_llm_prompt_short(subgraph: dict, event_json: dict) -> str:
    event_block = json.dumps(event_json, indent=2)

    # Summarize subgraph
    enc = next((n for n in subgraph["nodes"] if n.get("type") == "Encounter"), None)
    vessels = [n for n in subgraph["nodes"] if n.get("type") == "Vessel"]
    if not enc or len(vessels) < 2:
        subgraph_block = "Subgraph incomplete."
    else:
        e = enc["props"]
        A, B = vessels[0]["props"], vessels[1]["props"]
        lines = [
            f"EncounterEvent:",
            f"  DayUTC: {e.get('DayUTC')}",
            f"  TimeBlockUTC: {e.get('TimeBlockUTC')}",
            f"  Zone (Zone.zoneLabel): {e.get('Zone')}",
            f"  minSeparation_nm: {e.get('MinSepNM')}",
            f"  coLocationDuration_min: {e.get('DurationMin')}",
            f"  crossFlag: {e.get('CrossFlag')}",
            f"  AttentionRequired: {e.get('AttentionRequired')}",
            f"  reasons: {', '.join(e.get('Reasons', [])) if e.get('Reasons') else '(none)'}",
            "",
            f"Vessel A (Vessel Identity):",
            f"  mmsi (vesselID): {A.get('VesselID')}",
            f"  vesselType: {A.get('Type')}",
            f"  flag: {A.get('Flag')}",
            f"  lastPort: {A.get('LastPort')}",
            f"  WeatherOK: {A.get('WeatherOK')}",
            f"  OSINT48h: {A.get('OSINT48h')}",
            "",
            f"Vessel B (Vessel Identity):",
            f"  mmsi (vesselID): {B.get('VesselID')}",
            f"  vesselType: {B.get('Type')}",
            f"  flag: {B.get('Flag')}",
            f"  lastPort: {B.get('LastPort')}",
            f"  WeatherOK: {B.get('WeatherOK')}",
            f"  OSINT48h: {B.get('OSINT48h')}",
        ]
        subgraph_block = "\n".join(lines)

    minimal_schema = """
[KG Schema - Encounter Events Only]
Event → Behavior Event → Encounter Event

Key Properties:
- Event.startTime, Event.endTime, Event.location (→ Zone)
- Event.validatedBy, Event.explainedBy
- Encounter Event.minSeparation_nm, Encounter Event.coLocationDuration_min
- Encounter Event.sameEEZ
- Vessel Identity.mmsi, Vessel Identity.flag, Vessel Identity.vesselType
- Zone.zoneLabel (e.g., EEZ:Philippines, HighSeas:SouthChinaSea)
    """

    prompt = f"""You are a maritime intelligence analyst. Write a narrative explanation grounded ONLY in the provided KG schema terms and event facts.

{minimal_schema}

[Task]
Generate ~200 words that cover:
1) Type hierarchy (Event → Behavior Event → Encounter Event)
2) When/Where (use startTime and Zone)
3) Participants (Vessel Identity: mmsi, flag, vesselType)
4) Why flagged (crossFlag, proximity metrics, zone type)
5) Evidence (quote property names)
6) Caveats

[Event Data]
{event_block}

[KG Facts]
{subgraph_block}

Do not invent data that is not present.
"""
    return prompt

def _call_openai_direct(prompt_text: str, max_tokens: int = 2000, temperature: float = 0.4) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set in environment.")

    print(f"[OpenAI] Sending {len(prompt_text)} chars (~{len(prompt_text)//4} tokens) to model={OPENAI_MODEL}...")
    if _OPENAI_STYLE == "new":
        client = OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a maritime intelligence analyst specializing in "
                        "vessel behavior analysis and illegal fishing detection."
                    ),
                },
                {"role": "user", "content": prompt_text},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = resp.choices[0].message.content
    else:
        openai.api_key = OPENAI_API_KEY
        resp = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a maritime intelligence analyst specializing in "
                        "vessel behavior analysis and illegal fishing detection."
                    ),
                },
                {"role": "user", "content": prompt_text},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = resp["choices"][0]["message"]["content"]

    if not text or not text.strip():
        return "(empty)"
    print(f"[OpenAI] ✓ Received {len(text)} chars")
    return text

def llm_explain(subgraph: dict, event_json: dict, out_txt_path: str, fallback_renderer) -> str:
    """
    Generate LLM narrative using OpenAI directly (bypassing AllegroGraph issues).
    Falls back to deterministic text if the LLM call fails or is too short.
    """
    prompt = _build_llm_prompt_short(subgraph, event_json)
    print(f"[LLM] Prompt size: {len(prompt)} chars (~{len(prompt)//4} tokens)")

    try:
        txt = _call_openai_direct(prompt, max_tokens=2000)
        if len(txt) < 100:
            print("[WARN] Short LLM response — using deterministic fallback")
            txt = fallback_renderer(event_json)
    except Exception as e:
        print(f"[ERROR] OpenAI failed: {e}")
        print("[INFO] Using deterministic fallback")
        txt = fallback_renderer(event_json)

    # Always write somewhere to satisfy helper signature; caller may delete if not needed.
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt

# =========================
# Debug helpers
# =========================
def list_attention_encounters(conn):
    uris = []
    for st in conn.getStatements(None, RDF.TYPE, Encounter, None):
        e = st.getSubject()
        if _bool_of(conn, e, attention):
            uris.append(str(e))
    return uris

def debug_counts(conn):
    total_enc = sum(1 for _ in conn.getStatements(None, RDF.TYPE, Encounter, None))
    attn = 0
    non  = 0
    for st in conn.getStatements(None, RDF.TYPE, Encounter, None):
        e = st.getSubject()
        if _bool_of(conn, e, attention):
            attn += 1
        else:
            non += 1
    print(f"[DEBUG] Encounters total={total_enc}, attention={attn}, non={non}")

def show_attention_examples(conn, uris, limit=10):
    print(f"--- Attention encounters (up to {limit}) ---")
    for u in uris[:limit]:
        e = URI(u)
        day   = _obj_of(conn, e, dayUTC)
        block = _obj_of(conn, e, timeBlockUTC)
        z_node = None
        for st in conn.getStatements(e, within, None, None):
            z_node = st.getObject()
            break
        zone = _obj_of(conn, z_node, zoneName) if z_node else "(zone node)"
        vs = [st.getObject() for st in conn.getStatements(e, involves, None, None)]
        vids = []
        for vnode in vs:
            vids.append(_obj_of(conn, vnode, vesselID))
        print(
            f"{day} {block} {zone} :: {vids}  "
            f"minSep={_float_of(conn,e,minSepNM)} dur={_float_of(conn,e,durationMin)}"
        )

# =========================
# Main
# =========================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    data_conn = connect_repo(REPO)
    print("Connected to data repo:", REPO)

    if not OPENAI_API_KEY:
        print("[WARN] OPENAI_API_KEY env var not set — LLM step will fall back to deterministic text.")

    # Clean start
    data_conn.clear()

    print("Loading raw TSV…")
    load_raw_tsv(data_conn, TSV_PATH)
    print("Loaded.")

    print("Materializing Encounter composites…")
    materialize_encounters(data_conn)
    print("Done.")

    print("Listing attention-required encounters…")
    attn = list_attention_encounters(data_conn)
    debug_counts(data_conn)
    show_attention_examples(data_conn, attn)

    if not attn:
        print("No attention encounters found.")
        data_conn.close()
        return

    # --- Combined aggregates ---
    all_events            = []   # array of event dicts (in order)
    all_events_by_id      = {}   # dict keyed by eventId
    all_subgraphs_by_id   = {}   # dict keyed by eventId
    all_verif_rows        = []   # list of dict rows for big CSV
    all_det_narrs         = []   # list of deterministic narrative strings
    all_llm_narrs         = []   # list of LLM narrative strings

    for i, u in enumerate(attn, 1):
        sg = get_encounter_subgraph(data_conn, u)
        if not sg:
            continue

        # Optional per-encounter subgraph
        if WRITE_INDIVIDUAL:
            out_sg = os.path.join(OUT_DIR, f"encounter_subgraph_{i}.json")
            with open(out_sg, "w", encoding="utf-8") as f:
                json.dump(sg, f, indent=2)
            print("Wrote:", out_sg)

        ev = subgraph_to_event(sg)

        if WRITE_INDIVIDUAL:
            out_ev = os.path.join(OUT_DIR, f"event_{i}.json")
            with open(out_ev, "w", encoding="utf-8") as f:
                json.dump(ev, f, indent=2)
            print("Wrote:", out_ev)

        # Deterministic narrative + verification
        txt_local = render_narrative_kg(ev, schema_terms=None, style="full")
        vdf = verify_narrative_strict(ev, txt_local)
        vdf.insert(0, "EncounterIndex", i)
        vdf.insert(1, "EventId", ev["eventId"])

        if WRITE_INDIVIDUAL:
            out_txt_local = os.path.join(OUT_DIR, f"narrative_{i}.txt")
            with open(out_txt_local, "w", encoding="utf-8") as f:
                f.write(txt_local)
            out_ver = os.path.join(OUT_DIR, f"verification_{i}.csv")
            vdf.to_csv(out_ver, index=False)
            print("Wrote:", out_txt_local, "and", out_ver)

        # LLM narrative via OpenAI (with deterministic fallback)
        temp_narr_llm_path = os.path.join(OUT_DIR, f"narrative_llm_{i}.txt")
        llm_txt = llm_explain(
            sg,
            ev,
            temp_narr_llm_path,
            fallback_renderer=lambda evv: render_narrative_kg(evv, None, "full"),
        )
        if WRITE_INDIVIDUAL:
            print("Wrote LLM narrative to:", temp_narr_llm_path)
        else:
            # remove temp file if we don't want per-encounter artifacts
            try:
                os.remove(temp_narr_llm_path)
            except FileNotFoundError:
                pass
            print("LLM narrative generated.")

        # ---------- Append to combined aggregates ----------
        all_events.append(ev)
        all_events_by_id[ev["eventId"]] = ev
        all_subgraphs_by_id[ev["eventId"]] = sg
        all_det_narrs.append(txt_local)
        all_llm_narrs.append(llm_txt)

        for _, row in vdf.iterrows():
            all_verif_rows.append(row.to_dict())

    # ---------- Write combined artifacts ----------
    if COMBINE_OUTPUTS:
        # events: dict keyed by eventId
        combined_events_path = os.path.join(OUT_DIR, "encounters_all.json")
        with open(combined_events_path, "w", encoding="utf-8") as f:
            json.dump(all_events_by_id, f, indent=2)
        print("Wrote combined events JSON (by id):", combined_events_path)

        # events: array
        combined_events_arr_path = os.path.join(OUT_DIR, "encounters_all_array.json")
        with open(combined_events_arr_path, "w", encoding="utf-8") as f:
            json.dump(all_events, f, indent=2)
        print("Wrote combined events ARRAY JSON:", combined_events_arr_path)

        # subgraphs: dict keyed by eventId
        combined_subgraphs_path = os.path.join(OUT_DIR, "subgraphs_all.json")
        with open(combined_subgraphs_path, "w", encoding="utf-8") as f:
            json.dump(all_subgraphs_by_id, f, indent=2)
        print("Wrote combined subgraphs JSON (by id):", combined_subgraphs_path)

        # verification CSV (big table)
        if all_verif_rows:
            ver_df = pd.DataFrame(all_verif_rows)
            combined_ver_path = os.path.join(OUT_DIR, "verification_all.csv")
            ver_df.to_csv(combined_ver_path, index=False)
            print("Wrote combined verification CSV:", combined_ver_path)

        # narratives (deterministic) — one Markdown with separators
        det_md = ["# Deterministic Narratives (All)\n\n"]
        for idx, (ev, txt) in enumerate(zip(all_events, all_det_narrs), 1):
            det_md.append(f"## Encounter {idx} — {ev['eventId']}\n\n{txt}\n\n---\n\n")
        det_path = os.path.join(OUT_DIR, "narratives_deterministic_all.txt")
        with open(det_path, "w", encoding="utf-8") as f:
            f.write("".join(det_md))
        print("Wrote combined deterministic narratives:", det_path)

        # narratives (LLM) — one Markdown with separators
        llm_md = ["# LLM Narratives (All)\n\n"]
        for idx, (ev, txt) in enumerate(zip(all_events, all_llm_narrs), 1):
            llm_md.append(f"## Encounter {idx} — {ev['eventId']}\n\n{txt}\n\n---\n\n")
        llm_path = os.path.join(OUT_DIR, "narratives_llm_all.txt")
        with open(llm_path, "w", encoding="utf-8") as f:
            f.write("".join(llm_md))
        print("Wrote combined LLM narratives:", llm_path)

    data_conn.close()

if __name__ == "__main__":
    main()
