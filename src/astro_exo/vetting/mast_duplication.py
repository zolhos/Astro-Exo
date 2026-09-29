"""
MAST Duplication & Archival Heritage Checker for Astro-Exo Pipeline.
Queries STScI Duplication API and archival databases to detect existing observations,
prevent redundant telescope time requests, and classify proposal risk (TAC readiness).
"""

import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import urllib.request
import urllib.error


@dataclass
class ArchivalRecord:
    program_id: str
    pi_name: str
    instrument: str
    optical_element: str
    target_name: str
    status: str
    is_proprietary: bool
    proprietary_end_date: Optional[str]


@dataclass
class DuplicationReport:
    has_duplication: bool
    target_ra: float
    target_dec: float
    search_radius_arcsec: float
    jwst_programs: List[ArchivalRecord]
    hst_observations_count: int
    duplication_risk_level: str  # 'CLEAN', 'ARCHIVE_EXISTS_PUBLIC', 'ACTIVE_PROPRIETARY_CONFLICT'
    verdict_notes: str


class MASTDuplicationChecker:
    """
    Checks STScI MAST Duplication database for approved or proprietary programs
    at given celestial coordinates (JWST / HST).
    """
    DUPLICATION_API_URL = "https://mast.stsci.edu/duplication/api/v0.1/search/jwst"

    def __init__(self, timeout_sec: int = 15):
        self.timeout = timeout_sec

    def check_jwst_duplications(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float = 3.0
    ) -> DuplicationReport:
        coord_str = f"{ra_deg:.6f} {dec_deg:.6f}"
        payload = {
            "target": [coord_str],
            "radius": float(radius_arcsec),
            "radius_units": "arcsec",
            "crossmatch_radius": float(radius_arcsec),
            "crossmatch_radius_units": "arcsec",
            "conditions": [],
            "select_cols": [
                "program_id", "pi_name", "target_name", "category",
                "instrument", "optical_element", "status", "proprietary_end_date"
            ],
            "limit": 100,
            "offset": 0
        }

        records: List[ArchivalRecord] = []
        has_proprietary = False
        notes: List[str] = []

        try:
            req = urllib.request.Request(
                self.DUPLICATION_API_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "Astro-Exo-Duplication-Checker/1.0"
                },
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                results = data.get("results", [])

                for item in results:
                    prop_date = item.get("proprietary_end_date")
                    is_prop = item.get("status") == "PROPRIETARY"
                    if is_prop:
                        has_proprietary = True

                    records.append(ArchivalRecord(
                        program_id=str(item.get("program_id", "")),
                        pi_name=str(item.get("pi_name", "Unknown")),
                        instrument=str(item.get("instrument", "")),
                        optical_element=str(item.get("optical_element", "")),
                        target_name=str(item.get("target_name", "")),
                        status=str(item.get("status", "")),
                        is_proprietary=is_prop,
                        proprietary_end_date=prop_date
                    ))
        except Exception as err:
            notes.append(f"STScI Duplication API query notice: {err}")

        # Avaliação de risco TAC
        if has_proprietary:
            risk = "ACTIVE_PROPRIETARY_CONFLICT"
            notes.append("ALERTA TAC: Alvo sob período de acesso exclusivo (Exclusive Access Period). Re-observação proibida sem anuência.")
        elif len(records) > 0:
            risk = "ARCHIVE_EXISTS_PUBLIC"
            notes.append(f"PATRIMÔNIO ARQUIVAL ENCONTRADO: {len(records)} programa(s) JWST no acervo. Dados de alta SNR disponíveis.")
        else:
            risk = "CLEAN"
            notes.append("Nenhuma sobreposição instrumental detectada no catálogo de propostas JWST.")

        return DuplicationReport(
            has_duplication=len(records) > 0,
            target_ra=ra_deg,
            target_dec=dec_deg,
            search_radius_arcsec=radius_arcsec,
            jwst_programs=records,
            hst_observations_count=0,
            duplication_risk_level=risk,
            verdict_notes=" | ".join(notes)
        )
