"""Zero-CSV microscope folder auto-discovery for CellProfiler LoadData CSV generation.

Supports out-of-the-box folder scanning for:
  1. Revvity / PerkinElmer Opera Phenix & Operetta (`r01c01f01p01-ch1sk1fk1fl1.tiff` or `Images/` subfolder)
  2. Molecular Devices ImageXpress (`*_A01_s1_w1*.tif*` / `A01_s01_w1.tif`)
  3. Yokogawa CV7000 / CV8000 / CQ1 (`*_A01_*F001*Z01C01.tif*`)
  4. Generic `<Well>_<Site>_<ChannelToken>.tif*` with `--channel-map DNA=ch1,ER=ch2,...`
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

DEFAULT_5CH_INDEX_MAP: Dict[str, str] = {
    "1": "DNA",
    "2": "ER",
    "3": "RNA",
    "4": "AGP",
    "5": "Mito",
}

JUMP_ILLUM_TO_ANALYSIS_ROLE: Dict[str, str] = {
    "DNA": "DNA",
    "ER": "ER",
    "RNA": "RNA",
    "AGP": "WGPhalloidin",
    "Mito": "Mito",
}

_PHENIX_RE = re.compile(
    r"^r(?P<row>\d{2})c(?P<col>\d{2})f(?P<site>\d{2,3})p(?P<plane>\d{2})-ch(?P<ch>\d+)",
    re.IGNORECASE,
)
_IMAGEXPRESS_RE = re.compile(
    r"(?:^|_)(?P<well>[A-P]\d{2})_s(?P<site>\d+)_w(?P<ch>\d+)",
    re.IGNORECASE,
)
_YOKOGAWA_RE = re.compile(
    r"(?:^|_)(?P<well>[A-P]\d{2})_.*F(?P<site>\d+).*?(?:Z(?P<plane>\d+))?C(?P<ch>\d+)",
    re.IGNORECASE,
)
_GENERIC_WELL_SITE_RE = re.compile(
    r"(?:^|_)(?P<well>[A-P]\d{2})(?:[_-]s(?:ite)?(?P<site>\d+)|[_-]f(?P<field>\d+))?",
    re.IGNORECASE,
)


def _rc_to_well(row: int, col: int) -> str:
    if 1 <= row <= 26:
        return f"{chr(ord('A') + row - 1)}{col:02d}"
    return f"R{row:02d}C{col:02d}"


def parse_channel_map(spec: Optional[str]) -> Dict[str, str]:
    """Parse `'DNA=1,ER=2,RNA=3,AGP=4,Mito=5'` or `'DNA=DAPI,ER=ConA,...'` into `{token: role}`."""
    if not spec or spec.strip().lower() == "auto":
        return dict(DEFAULT_5CH_INDEX_MAP)
    token_to_role: Dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected ROLE=TOKEN in --channel-map, got {item!r}")
        role, tok = [x.strip() for x in item.split("=", 1)]
        norm_tok = re.sub(r"^(?:ch|w|c)0*", "", tok, flags=re.IGNORECASE) or tok
        token_to_role[tok] = role
        token_to_role[norm_tok] = role
    return token_to_role


def discover_plate_images(
    input_dir: Path,
    *,
    plate_id: Optional[str] = None,
    channel_map_spec: Optional[str] = None,
    allow_incomplete_fovs: bool = False,
) -> Tuple[str, List[str], List[Dict[str, object]]]:
    """Scan `input_dir` (or `input_dir/Images`) and return `(plate_id, roles, fov_records)`."""
    input_dir = Path(input_dir).resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input image directory does not exist: {input_dir}")

    images_dir = input_dir / "Images" if (input_dir / "Images").is_dir() else input_dir
    resolved_plate = plate_id or (input_dir.name if images_dir != input_dir else input_dir.parent.name)
    resolved_plate = re.sub(r"[^A-Za-z0-9_.-]+", "_", resolved_plate).strip("_") or "Plate"

    tok_map = parse_channel_map(channel_map_spec)
    tiffs = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".png") and not p.name.startswith(".")
    )
    if not tiffs:
        raise FileNotFoundError(f"No .tif/.tiff/.png image files found in {images_dir}")

    # Group by (well, site, role) -> list of (z_plane, Path)
    grouped: Dict[Tuple[str, int], Dict[str, List[Tuple[int, Path]]]] = defaultdict(lambda: defaultdict(list))
    seen_roles: List[str] = []

    for fp in tiffs:
        stem = fp.stem
        well: Optional[str] = None
        site = 1
        plane = 1
        role: Optional[str] = None

        m_ph = _PHENIX_RE.match(stem)
        if m_ph:
            well = _rc_to_well(int(m_ph.group("row")), int(m_ph.group("col")))
            site = int(m_ph.group("site"))
            plane = int(m_ph.group("plane"))
            ch_num = str(int(m_ph.group("ch")))
            role = tok_map.get(ch_num) or tok_map.get(f"ch{ch_num}")
        else:
            m_ix = _IMAGEXPRESS_RE.search(stem)
            if m_ix and "_thumb" not in stem.lower():
                well = m_ix.group("well").upper()
                site = int(m_ix.group("site"))
                ch_num = str(int(m_ix.group("ch")))
                role = tok_map.get(ch_num) or tok_map.get(f"w{ch_num}")
            else:
                m_yk = _YOKOGAWA_RE.search(stem)
                if m_yk:
                    well = m_yk.group("well").upper()
                    site = int(m_yk.group("site"))
                    plane = int(m_yk.group("plane") or "1")
                    ch_num = str(int(m_yk.group("ch")))
                    role = tok_map.get(ch_num) or tok_map.get(f"C{ch_num}")
                else:
                    m_gen = _GENERIC_WELL_SITE_RE.search(stem)
                    if m_gen:
                        well = m_gen.group("well").upper()
                        site = int(m_gen.group("site") or m_gen.group("field") or "1")
                        for tok, r_cand in tok_map.items():
                            if len(tok) >= 2 and tok.lower() in stem.lower():
                                role = r_cand
                                break

        if well is None or role is None:
            continue
        if role not in seen_roles:
            seen_roles.append(role)
        grouped[(well, site)][role].append((plane, fp))

    if not grouped:
        raise ValueError(
            f"Could not match microscopy filenames in {images_dir}. "
            "Pass `--channel-map DNA=...,ER=...,RNA=...,AGP=...,Mito=...` or supply `--load-data <csv>`."
        )

    expected_roles = list(dict.fromkeys(tok_map.values()))
    missing_plate_roles = [r for r in expected_roles if r not in seen_roles]
    if missing_plate_roles:
        raise ValueError(
            f"Plate directory {images_dir} is missing expected channel(s): {', '.join(missing_plate_roles)} "
            f"(discovered {seen_roles}; expected {expected_roles}). "
            "Restore the missing channel TIFFs or pass an explicit `--channel-map` matching your assay."
        )

    # Keep complete FOVs that contain all discovered roles; select central/highest Z-plane if multi-plane
    canonical_order = [r for r in ("DNA", "ER", "RNA", "AGP", "Mito", "Brightfield") if r in seen_roles]
    for r in seen_roles:
        if r not in canonical_order:
            canonical_order.append(r)

    records: List[Dict[str, object]] = []
    incomplete_examples: List[str] = []
    n_incomplete = 0
    for (well, site) in sorted(grouped.keys()):
        rmap = grouped[(well, site)]
        missing_roles = [r for r in canonical_order if r not in rmap]
        if missing_roles:
            n_incomplete += 1
            if len(incomplete_examples) < 5:
                incomplete_examples.append(f"{well} site {site} (missing {', '.join(missing_roles)})")
            continue
        rec: Dict[str, object] = {
            "Metadata_Plate": str(resolved_plate),
            "Metadata_Well": well,
            "Metadata_Site": int(site),
        }
        for r in canonical_order:
            planes = sorted(rmap[r], key=lambda t: t[0])
            chosen_fp = planes[len(planes) // 2][1]
            rec[r] = chosen_fp
        records.append(rec)

    if n_incomplete > 0:
        detail = "; ".join(incomplete_examples)
        if not allow_incomplete_fovs:
            raise ValueError(
                f"Discovered {n_incomplete} incomplete FOV(s) in {images_dir} missing expected channels "
                f"(expected {canonical_order}; e.g. {detail}). "
                "Restore the missing channel TIFFs or pass `--allow-incomplete-fovs` to skip incomplete fields."
            )
        print(
            f"[cp4-fast] WARNING: Skipping {n_incomplete} incomplete FOV(s) missing channels (e.g. {detail})",
            flush=True,
        )

    if not records:
        raise ValueError(f"No complete multi-channel FOVs discovered in {images_dir} for roles {canonical_order}")
    return resolved_plate, canonical_order, records


def build_load_data_csvs(
    input_dir: Path,
    out_csv_dir: Path,
    *,
    illum_dir: Optional[Path] = None,
    plate_id: Optional[str] = None,
    channel_map_spec: Optional[str] = None,
    use_jump_wgphalloidin_alias: bool = True,
    allow_incomplete_fovs: bool = False,
    illum_ext: str = "npy",
    illum_files_by_role: Optional[Dict[str, Union[str, Path]]] = None,
) -> Tuple[Path, Optional[Path], str, List[str], int]:
    """Generate `load_data_illum.csv` and (when `illum_dir` or `illum_files_by_role` is provided)
    `load_data_with_illum.csv`.

    When `illum_files_by_role` is supplied (mapping channel role -> exact illumination file path),
    `PathName_Illum*` / `FileName_Illum*` columns are populated strictly from those resolved files
    rather than assuming `<plate>_Illum<role>.npy`.
    """
    out_csv_dir = Path(out_csv_dir).resolve()
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    resolved_plate, roles, records = discover_plate_images(
        input_dir,
        plate_id=plate_id,
        channel_map_spec=channel_map_spec,
        allow_incomplete_fovs=allow_incomplete_fovs,
    )

    illum_rows: List[Dict[str, object]] = []
    analysis_rows: List[Dict[str, object]] = []
    resolved_illum_dir = Path(illum_dir).resolve() if illum_dir is not None else None
    wants_analysis_csv = resolved_illum_dir is not None or illum_files_by_role is not None
    norm_ext = str(illum_ext).lstrip(".").strip() or "npy"

    resolved_by_role: Optional[Dict[str, Path]] = None
    if illum_files_by_role is not None:
        resolved_by_role = {}
        for role_k, fp_v in illum_files_by_role.items():
            p_obj = Path(fp_v)
            if not p_obj.is_absolute() and resolved_illum_dir is not None:
                p_obj = resolved_illum_dir / p_obj
            resolved_by_role[str(role_k)] = p_obj.resolve()

    for rec in records:
        base_meta = {
            "Metadata_Plate": rec["Metadata_Plate"],
            "Metadata_Well": rec["Metadata_Well"],
            "Metadata_Site": rec["Metadata_Site"],
        }
        ir = dict(base_meta)
        ar = dict(base_meta)
        for r in roles:
            fp = Path(rec[r])  # type: ignore[arg-type]
            ir[f"PathName_Orig{r}"] = str(fp.parent)
            ir[f"FileName_Orig{r}"] = fp.name

            cp_role = JUMP_ILLUM_TO_ANALYSIS_ROLE.get(r, r) if use_jump_wgphalloidin_alias else r
            ar[f"PathName_Orig{cp_role}"] = str(fp.parent)
            ar[f"FileName_Orig{cp_role}"] = fp.name
            if resolved_by_role is not None:
                if r in resolved_by_role:
                    illum_fp = resolved_by_role[r]
                    ar[f"PathName_Illum{cp_role}"] = str(illum_fp.parent)
                    ar[f"FileName_Illum{cp_role}"] = illum_fp.name
            elif resolved_illum_dir is not None:
                ar[f"PathName_Illum{cp_role}"] = str(resolved_illum_dir)
                ar[f"FileName_Illum{cp_role}"] = f"{resolved_plate}_Illum{r}.{norm_ext}"
        illum_rows.append(ir)
        if wants_analysis_csv:
            analysis_rows.append(ar)

    illum_csv = out_csv_dir / "load_data_illum.csv"
    pd.DataFrame(illum_rows).to_csv(illum_csv, index=False)

    analysis_csv: Optional[Path] = None
    if wants_analysis_csv:
        analysis_csv = out_csv_dir / "load_data_with_illum.csv"
        pd.DataFrame(analysis_rows).to_csv(analysis_csv, index=False)

    return illum_csv, analysis_csv, resolved_plate, roles, len(records)
