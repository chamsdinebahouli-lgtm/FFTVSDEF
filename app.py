"""
app.py
------
Analyseur Électrique DC & Diagnostic Spectral Électromécanique - Application Streamlit (v2.6).

Principales fonctionnalités :
1. Estimateur spectral de Welch (fenêtre fixe en secondes, Hanning, recouvrement 50 %)
   indépendant de la durée totale d'enregistrement et de la fréquence d'échantillonnage.
2. Gestion dédiée des essais d'intervention sans défectivité mesurée : exclus du calcul
   des coefficients Pearson / Spearman (aucune imputation artificielle à 0), mais projetés
   visuellement sur les graphiques et comparés à leur système de référence avant/après essai.
3. Énergies RMS par bandes fréquentielles physiques en % DC (0.02-1 Hz, 1-10 Hz, 10-25 Hz),
   bornées à la fréquence de coupure commune, THD harmonique et part de bruit hors-pic.
4. Suivi des fréquences cinématiques de la chaîne de transmission et détection automatique
   des pics spectraux.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks, welch
from scipy.stats import kurtosis, pearsonr, rankdata, skew, spearmanr

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# LOGIQUE MÉTIER : Spectres (Welch / FFT), Normalisation % DC, Bandes d'énergie
# =============================================================================


class ModeSpectral(str, Enum):
    """Méthode d'estimation spectrale."""

    WELCH = "welch"          # Recommandé : PSD moyennée par fenêtres fixes (indépendant de N)
    FFT_HANNING = "hanning"  # FFT globale avec fenêtre de Hanning
    FFT_BRUTE = "brute"      # Ancien mode : FFT sans fenêtre, lecture au bin le plus proche

    @classmethod
    def from_label_ui(cls, label: str) -> "ModeSpectral":
        if label.startswith("Welch"):
            return cls.WELCH
        if label.startswith("FFT Hanning"):
            return cls.FFT_HANNING
        return cls.FFT_BRUTE


class UniteTemps(str, Enum):
    """Unité de la colonne temps dans le fichier source."""

    MILLISECONDES = "ms"
    SECONDES = "s"


@dataclass(frozen=True)
class ResultatSpectral:
    """Résultat d'un calcul spectral sur un signal temporel."""

    freq: np.ndarray
    amplitude_v: np.ndarray      # Amplitude crête équivalente en Volts
    psd_v2_hz: np.ndarray        # Densité spectrale de puissance en V^2/Hz (pour intégration par bande)
    dt: float
    fs: float
    duree_s: float
    resolution_hz: float
    n_points: int
    dc: float


class DonneesInsuffisantesError(ValueError):
    """Levée quand un signal est trop court ou dégénéré pour être analysé."""


class OngletInvalideError(ValueError):
    """Levée quand un onglet Excel n'a pas le format attendu (temps, signal)."""


def detecter_dt(temps: np.ndarray, unite: UniteTemps = UniteTemps.MILLISECONDES) -> float:
    """Détecte le pas d'échantillonnage médian (dt) en secondes."""
    t_clean = temps[~np.isnan(temps)].astype(float)
    diffs = np.diff(t_clean)
    diffs_pos = diffs[diffs > 0]
    if len(diffs_pos) == 0:
        raise DonneesInsuffisantesError(
            "Impossible de déterminer le pas d'échantillonnage : "
            "la colonne temps ne contient pas d'intervalles positifs."
        )
    facteur = 1000.0 if unite == UniteTemps.MILLISECONDES else 1.0
    return float(np.median(diffs_pos) / facteur)


def calculer_spectre(
    signal: np.ndarray,
    dt: float,
    mode: ModeSpectral,
    duree_fenetre_welch_s: float = 40.0,
) -> ResultatSpectral:
    """
    Calcule le spectre d'amplitude crête (V) et la PSD (V^2/Hz) du signal centré.
    En mode WELCH, utilise des segments de durée fixe `duree_fenetre_welch_s`
    (ou la durée totale si le signal est plus court) avec recouvrement de 50 %.
    """
    x = np.asarray(signal, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)

    if n < 16:
        raise DonneesInsuffisantesError(f"Signal trop court pour une analyse spectrale (n={n} points).")
    if dt <= 0:
        raise DonneesInsuffisantesError(f"Pas d'échantillonnage invalide (dt={dt}).")

    fs = 1.0 / dt
    duree_s = n * dt
    dc = float(np.mean(x))
    x_centre = x - dc

    if mode == ModeSpectral.WELCH:
        nperseg = min(n, max(16, int(round(duree_fenetre_welch_s * fs))))
        noverlap = nperseg // 2
        # scaling="spectrum" fournit la puissance crête/2 (V_rms^2 par bin) pour les raies pures
        freq, spec_power = welch(
            x_centre, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, scaling="spectrum"
        )
        _, psd_density = welch(
            x_centre, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, scaling="density"
        )
        amplitude_v = np.sqrt(np.maximum(0.0, spec_power) * 2.0)
        # Correction du bin DC (0 Hz) et Nyquist si présent
        amplitude_v[0] = np.sqrt(max(0.0, spec_power[0]))
        resolution_hz = fs / nperseg
    elif mode == ModeSpectral.FFT_HANNING:
        fenetre = np.hanning(n)
        fft_vals = np.abs(rfft(x_centre * fenetre))
        amplitude_v = fft_vals * (2.0 / np.sum(fenetre))
        freq = rfftfreq(n, d=dt)
        resolution_hz = 1.0 / duree_s
        # PSD équivalente (V^2/Hz) compatible avec intégration trapézoïdale -> variance
        enbw_bins = n * np.sum(fenetre**2) / (np.sum(fenetre) ** 2)
        psd_density = (amplitude_v**2) / (2.0 * resolution_hz * enbw_bins)
    else:
        fft_vals = np.abs(rfft(x_centre))
        amplitude_v = fft_vals * (2.0 / n)
        freq = rfftfreq(n, d=dt)
        resolution_hz = 1.0 / duree_s
        psd_density = (amplitude_v**2) / (2.0 * resolution_hz)

    return ResultatSpectral(
        freq=freq,
        amplitude_v=amplitude_v,
        psd_v2_hz=psd_density,
        dt=dt,
        fs=fs,
        duree_s=duree_s,
        resolution_hz=resolution_hz,
        n_points=n,
        dc=dc,
    )


def amplitude_relative_pct(amplitude_v: float, dc: float) -> float:
    """Exprime une amplitude en % de la composante continue (DC)."""
    if abs(dc) < 1e-9:
        return 0.0
    return float(amplitude_v / abs(dc) * 100.0)


def rms_bande_pct_dc(res: ResultatSpectral, f_min: float, f_max: float) -> float:
    """
    Intègre la densité spectrale de puissance (PSD) entre `f_min` et `f_max`
    et retourne la valeur RMS correspondante exprimée en % de la tension DC.
    Indépendant de la durée d'acquisition et de la fréquence d'échantillonnage
    tant que f_max <= f_Nyquist.
    """
    if abs(res.dc) < 1e-9:
        return 0.0
    f_hi = min(f_max, float(res.freq[-1]))
    if f_hi <= f_min:
        return 0.0
    mask = (res.freq >= f_min) & (res.freq <= f_hi)
    if np.sum(mask) < 2:
        return 0.0
    psd_seg = res.psd_v2_hz[mask]
    freq_seg = res.freq[mask]
    puissance_v2 = float(np.sum(0.5 * (psd_seg[1:] + psd_seg[:-1]) * np.diff(freq_seg)))
    rms_v = np.sqrt(max(0.0, puissance_v2))
    return float(rms_v / abs(res.dc) * 100.0)


def extraire_amplitude(
    resultat: ResultatSpectral,
    freq_cible: float,
    mode: ModeSpectral,
    tolerance_relative: float = 0.03,
) -> float:
    """
    Extrait l'amplitude à une fréquence cible avec une fenêtre hybride :
    max(tolerance_relative * freq_cible, 1.5 * resolution_hz), ce qui évite
    de manquer les raies très basses fréquences (0.0167 Hz, 0.0556 Hz).
    """
    freq, amp = resultat.freq, resultat.amplitude_v

    if mode == ModeSpectral.FFT_BRUTE:
        idx = int(np.argmin(np.abs(freq - freq_cible)))
        return float(amp[idx])

    demi_largeur = max(freq_cible * tolerance_relative, 1.5 * resultat.resolution_hz)
    f_min = max(resultat.resolution_hz * 0.5, freq_cible - demi_largeur)
    f_max = freq_cible + demi_largeur
    mask = (freq >= f_min) & (freq <= f_max)

    if np.any(mask):
        k = int(np.flatnonzero(mask)[np.argmax(amp[mask])])
        # Puissance du lobe principal de Hann (k ± 2) : insensible à la position entre deux raies
        p = np.sum(resultat.psd_v2_hz[max(1, k - 2): k + 3]) * resultat.resolution_hz
        return float(np.sqrt(2.0 * p))

    idx = int(np.argmin(np.abs(freq - freq_cible)))
    return float(amp[idx])


def calculer_thd_harmonique(
    resultat: ResultatSpectral,
    f_fondamentale: float = 3.68,
    n_harmoniques: int = 5,
    f_max_nyquist: float = 25.0,
) -> float:
    """
    Calcule le vrai Taux de Distorsion Harmonique (THD au sens IEC) d'une
    fréquence mécanique fondamentale (par défaut 3.68 Hz, 2nd étage réducteur) :
    sqrt(sum_{k=2..K} A(k*f0)^2) / A(f0) * 100, borné à f_max_nyquist.
    """
    a_fond = extraire_amplitude(resultat, f_fondamentale, ModeSpectral.WELCH, tolerance_relative=0.025)
    if a_fond < 1e-9:
        return 0.0

    somme_carres_harm = 0.0
    for k in range(2, n_harmoniques + 1):
        fk = k * f_fondamentale
        if fk > min(f_max_nyquist, float(resultat.freq[-1])):
            break
        ak = extraire_amplitude(resultat, fk, ModeSpectral.WELCH, tolerance_relative=0.02)
        somme_carres_harm += ak**2

    return float(np.sqrt(somme_carres_harm) / a_fond * 100.0)


def calculer_metriques_avancees(
    signal: np.ndarray,
    res: ResultatSpectral,
    f_max_commune: float = 25.0,
) -> dict[str, float]:
    """
    Calcule les indicateurs temporels et spectraux normalisés (% DC) et bornés
    à une bande passante commune (`f_max_commune`, par défaut 25 Hz) afin que
    les enregistrements à 50 Hz (dt=20 ms) et 100 Hz (dt=10 ms) soient comparés
    sur exactement le même domaine fréquentiel.
    """
    x = np.asarray(signal, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)

    defaut = {
        "Offset DC (V)": 0.0,
        "RMS AC (% DC)": 0.0,
        "RMS AC (V)": 0.0,
        "Peak-to-Peak (% DC)": 0.0,
        "Crest Factor": 1.0,
        "Kurtosis": 3.0,
        "Skewness": 0.0,
        "RMS Bande <1 Hz (% DC)": 0.0,
        "RMS Bande 1-10 Hz (% DC)": 0.0,
        "RMS Bande 10 Hz-coupure (% DC)": 0.0,
        "RMS Total 0.02 Hz-coupure (% DC)": 0.0,
        "THD Harmonique 3.68 Hz (%)": 0.0,
        "Part Bruit Hors-Pic (%)": 0.0,
    }
    if n == 0 or abs(res.dc) < 1e-9:
        return defaut

    dc_val = res.dc
    x_ac = x - dc_val
    rms_ac_v = float(np.sqrt(np.mean(x_ac**2)))
    rms_ac_pct = float(rms_ac_v / abs(dc_val) * 100.0)

    peak_v = float(np.max(np.abs(x_ac)))
    p2p_v = float(np.max(x) - np.min(x))
    p2p_pct = float(p2p_v / abs(dc_val) * 100.0)
    crest_factor = float(peak_v / rms_ac_v) if rms_ac_v > 1e-9 else 1.0

    kurt = float(kurtosis(x_ac, fisher=False, bias=False)) if n > 3 else 3.0
    skw = float(skew(x_ac, bias=False)) if n > 2 else 0.0

    # Énergies RMS par bandes physiques (en % DC) sur [0.02, f_max_commune]
    b_basse = rms_bande_pct_dc(res, 0.02, 1.0)
    b_reducteur = rms_bande_pct_dc(res, 1.0, 10.0)
    b_moteur = rms_bande_pct_dc(res, 10.0, f_max_commune)
    b_totale_25 = rms_bande_pct_dc(res, 0.02, f_max_commune)

    # Part d'énergie hors du pic dominant dans [0.05, f_max_commune] (bornée 0-100 %)
    mask_25 = (res.freq >= 0.05) & (res.freq <= min(f_max_commune, float(res.freq[-1])))
    if np.any(mask_25) and b_totale_25 > 1e-9:
        idx = np.flatnonzero(mask_25)
        k = int(idx[np.argmax(res.amplitude_v[idx])])
        lobe = idx[np.abs(idx - k) <= 2]
        ratio_pic = float(np.sum(res.psd_v2_hz[lobe]) / max(np.sum(res.psd_v2_hz[idx]), 1e-30))
        part_hors_pic = float(max(0.0, 1.0 - ratio_pic) * 100.0)
    else:
        part_hors_pic = 0.0

    thd_368 = calculer_thd_harmonique(res, f_fondamentale=3.68, n_harmoniques=5, f_max_nyquist=f_max_commune)

    return {
        "Offset DC (V)": dc_val,
        "RMS AC (% DC)": rms_ac_pct,
        "RMS AC (V)": rms_ac_v,
        "Peak-to-Peak (% DC)": p2p_pct,
        "Crest Factor": crest_factor,
        "Kurtosis": kurt,
        "Skewness": skw,
        "RMS Bande <1 Hz (% DC)": b_basse,
        "RMS Bande 1-10 Hz (% DC)": b_reducteur,
        "RMS Bande 10 Hz-coupure (% DC)": b_moteur,
        "RMS Total 0.02 Hz-coupure (% DC)": b_totale_25,
        "THD Harmonique 3.68 Hz (%)": thd_368,
        "Part Bruit Hors-Pic (%)": part_hors_pic,
    }


def verifier_duree_et_resolution(
    res: ResultatSpectral, freq_cible: float, nb_periodes_min: float = 5.0
) -> str | None:
    """
    Vérifie que l'enregistrement couvre au moins `nb_periodes_min` périodes
    du phénomène cible et que la résolution spectrale permet de l'isoler.
    """
    if freq_cible <= 0:
        return None
    periode_s = 1.0 / freq_cible
    if res.duree_s < nb_periodes_min * periode_s:
        return f"durée {res.duree_s:.0f}s < {nb_periodes_min:.0f} périodes ({nb_periodes_min * periode_s:.0f}s)"
    if res.resolution_hz > 0.5 * freq_cible:
        return f"résolution Δf={res.resolution_hz:.4f} Hz trop large pour {freq_cible:.4f} Hz"
    return None



def trouver_systeme_reference(nom_essai: str, noms_connus: list[str]) -> str | None:
    """
    Rattache automatiquement un onglet d'essai/intervention à son système de
    référence lorsque son nom commence par l'identifiant d'un système connu
    (en choisissant le préfixe correspondant le plus long).
    """
    nom_clean = nom_essai.strip().lower()
    candidats = [
        n for n in noms_connus
        if n != nom_essai and nom_clean.startswith(n.strip().lower())
        # le préfixe doit être suivi d'un séparateur : « M10 » n'est pas un essai de « M1 »
        and not nom_clean[len(n.strip()):len(n.strip()) + 1].isalnum()
    ]
    if not candidats:
        return None
    return max(candidats, key=len)


def identifier_frequence_cible_proche(
    freq_detectee: float, freqs_cibles: dict[str, float], tolerance_relative: float = 0.05
) -> tuple[str | None, float | None]:
    """Rapproche une fréquence détectée d'une fréquence cinématique connue."""
    meilleur_nom, meilleur_ecart = None, None
    for nom, f_cible in freqs_cibles.items():
        if f_cible <= 0:
            continue
        ecart_relatif = abs(freq_detectee - f_cible) / f_cible
        if ecart_relatif <= tolerance_relative and (meilleur_ecart is None or ecart_relatif < meilleur_ecart):
            meilleur_nom, meilleur_ecart = nom, ecart_relatif
    return meilleur_nom, meilleur_ecart


def calculer_spectre_correlation(
    spectres: list[tuple[np.ndarray, np.ndarray]],
    defectivite: np.ndarray,
    freq_min: float,
    freq_max: float,
    n_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule Pearson et Spearman sur une grille fréquentielle commune."""
    freq_grid = np.linspace(freq_min, freq_max, n_points)
    n_machines = len(spectres)
    matrice_amp = np.zeros((n_machines, n_points))

    for i, (freq_m, amp_m) in enumerate(spectres):
        matrice_amp[i, :] = np.interp(freq_grid, freq_m, amp_m)

    def _pearson_par_colonne(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_centre = x - x.mean(axis=0, keepdims=True)
        y_centre = y - y.mean()
        numerateur = (x_centre * y_centre[:, None]).sum(axis=0)
        denominateur = np.sqrt((x_centre**2).sum(axis=0)) * np.sqrt((y_centre**2).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denominateur > 1e-12, numerateur / denominateur, 0.0)

    pearson_arr = _pearson_par_colonne(matrice_amp, defectivite)
    rangs_amp = np.apply_along_axis(rankdata, 0, matrice_amp)
    rangs_defect = rankdata(defectivite)
    spearman_arr = _pearson_par_colonne(rangs_amp, rangs_defect)

    return freq_grid, pearson_arr, spearman_arr


def corriger_bh(p_values: np.ndarray) -> np.ndarray:
    """Correction de Benjamini-Hochberg (q-values) pour les tests multiples."""
    p = np.asarray(p_values, dtype=float)
    ordre = np.argsort(p)
    q = p[ordre] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    resultat = np.empty_like(q)
    resultat[ordre] = np.minimum(q, 1.0)
    return resultat


def seuil_permutation_spearman(
    spectres: list[tuple[np.ndarray, np.ndarray]],
    defectivite: np.ndarray,
    freq_grid: np.ndarray,
    n_perm: int = 1000,
) -> float:
    """Seuil à 95 % du max |ρ| sur toutes les fréquences, obtenu en permutant la défectivité."""
    x = rankdata(np.array([np.interp(freq_grid, f, a) for f, a in spectres]), axis=0)
    x -= x.mean(axis=0)
    norme = np.linalg.norm(x, axis=0)
    x = x[:, norme > 1e-12] / norme[norme > 1e-12]
    y = rankdata(defectivite)
    y = (y - y.mean()) / np.linalg.norm(y - y.mean())
    rng = np.random.default_rng(0)
    maxima = [np.max(np.abs(rng.permutation(y) @ x)) for _ in range(n_perm)]
    return float(np.quantile(maxima, 0.95))


def pic_local_present(
    freq_m: np.ndarray,
    amp_m: np.ndarray,
    f_cible: float,
    tolerance_hz: float,
    facteur_proeminence: float = 3.0,
    largeur_fenetre_hz: float | None = None,
) -> bool:
    """Vérifie la présence d'un vrai pic émergeant du bruit de fond local."""
    if largeur_fenetre_hz is None:
        largeur_fenetre_hz = max(tolerance_hz * 5, 0.25)

    mask_fenetre = (freq_m >= f_cible - largeur_fenetre_hz) & (freq_m <= f_cible + largeur_fenetre_hz)
    if not np.any(mask_fenetre):
        return False

    amp_fenetre = amp_m[mask_fenetre]
    freq_fenetre = freq_m[mask_fenetre]
    bruit_local = float(np.median(amp_fenetre))

    mask_proche = (freq_fenetre >= f_cible - tolerance_hz) & (freq_fenetre <= f_cible + tolerance_hz)
    if not np.any(mask_proche):
        return False
    amp_proche_max = float(np.max(amp_fenetre[mask_proche]))

    if bruit_local < 1e-12:
        return amp_proche_max > 1e-9
    return amp_proche_max >= facteur_proeminence * bruit_local


def proportion_machines_avec_pic(
    spectres: list[tuple[np.ndarray, np.ndarray]],
    f_cible: float,
    tolerance_hz: float,
    facteur_proeminence: float = 3.0,
) -> float:
    """Pourcentage de machines ayant un pic physique net autour de f_cible."""
    if not spectres:
        return 0.0
    presences = [
        pic_local_present(freq_m, amp_m, f_cible, tolerance_hz, facteur_proeminence)
        for freq_m, amp_m in spectres
    ]
    return float(np.mean(presences)) * 100.0


def _convertir_serie_numerique(serie: pd.Series) -> pd.Series:
    """Convertit une série (potentiellement texte avec virgules ou lignes d'en-tête) en float."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie.astype(float)
    s_txt = serie.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(s_txt, errors="coerce")


def lire_onglet(xls: pd.ExcelFile, nom_onglet: str) -> pd.DataFrame:
    """
    Lit un onglet Excel de manière robuste :
    - gère les en-têtes vides, constitués uniquement d'espaces ou dupliqués,
    - tolère des lignes de métadonnées/unités en tête d'onglet ou des virgules décimales
      (fichiers bruts non nettoyés) en convertissant automatiquement les 2 premières
      colonnes exploitables en numérique.
    """
    df_raw = pd.read_excel(xls, sheet_name=nom_onglet)
    if df_raw.shape[1] < 2:
        raise OngletInvalideError(f"L'onglet '{nom_onglet}' contient moins de 2 colonnes.")

    # Sélection par position (iloc) pour éviter tout bug en cas de noms de colonnes dupliqués
    s_temps = _convertir_serie_numerique(df_raw.iloc[:, 0])
    s_sig = _convertir_serie_numerique(df_raw.iloc[:, 1])

    masque_valide = s_temps.notna() & s_sig.notna()
    n_valides = int(masque_valide.sum())
    if n_valides < 16:
        raise OngletInvalideError(
            f"L'onglet '{nom_onglet}' ne contient pas assez de couples numériques (temps, signal) "
            f"valides dans ses 2 premières colonnes ({n_valides} lignes numériques trouvées)."
        )

    nom_c0 = str(df_raw.columns[0]).strip() or "temps"
    nom_c1 = str(df_raw.columns[1]).strip() or "signal"
    if nom_c1 == nom_c0:
        nom_c1 = f"{nom_c1}_signal"

    df_clean = pd.DataFrame({
        nom_c0: s_temps[masque_valide].to_numpy(dtype=float),
        nom_c1: s_sig[masque_valide].to_numpy(dtype=float),
    })
    return df_clean


def lire_journal_defectivite(contenu: bytes) -> pd.DataFrame | None:
    """Lit le CSV de défectivité (UTF-8 ou Windows-1252, séparateur virgule ou point-virgule)."""
    colonnes = ["Système / Machine", "Niveau de défectivité"]
    for encodage in ("utf-8-sig", "cp1252"):
        for sep in (";", ","):
            try:
                df = pd.read_csv(io.BytesIO(contenu), sep=sep, encoding=encodage, dtype=str)
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                continue
            df.columns = [c.strip() for c in df.columns]
            if set(colonnes) <= set(df.columns):
                df[colonnes[0]] = df[colonnes[0]].astype(str).str.strip()
                return df[colonnes].drop_duplicates(subset=colonnes[0], keep="last")
    return None


def analyser_systeme(
    df: pd.DataFrame,
    col_temps: str,
    col_signal: str,
    mode: ModeSpectral,
    freqs_cibles: dict[str, float],
    unite_temps: UniteTemps = UniteTemps.MILLISECONDES,
    duree_fenetre_welch_s: float = 40.0,
    f_max_commune: float = 25.0,
) -> dict:
    """Pipeline complet d'analyse pour un onglet machine."""
    dt = detecter_dt(df[col_temps].values, unite=unite_temps)
    signal_brut = df[col_signal].values

    res_spec = calculer_spectre(
        signal_brut, dt=dt, mode=mode, duree_fenetre_welch_s=duree_fenetre_welch_s
    )
    metriques = calculer_metriques_avancees(signal_brut, res_spec, f_max_commune=f_max_commune)

    amplitudes_v: dict[str, float] = {}
    amplitudes_pct_dc: dict[str, float] = {}
    alertes_resolution: list[str] = []
    tolerance_relative = 0.03

    for nom_composant, f_cible in freqs_cibles.items():
        # Pour les très basses fréquences dont la période dépasse la fenêtre Welch,
        # on bascule automatiquement l'extraction ponctuelle sur une FFT Hanning pleine durée.
        if mode == ModeSpectral.WELCH and f_cible < max(0.1, 2.0 / duree_fenetre_welch_s):
            res_bf = calculer_spectre(signal_brut, dt=dt, mode=ModeSpectral.FFT_HANNING)
            amp_v = extraire_amplitude(res_bf, f_cible, ModeSpectral.FFT_HANNING, tolerance_relative)
            alerte = verifier_duree_et_resolution(res_bf, f_cible)
        else:
            amp_v = extraire_amplitude(res_spec, f_cible, mode, tolerance_relative)
            alerte = verifier_duree_et_resolution(res_spec, f_cible)

        amplitudes_v[nom_composant] = amp_v
        amplitudes_pct_dc[nom_composant] = amplitude_relative_pct(amp_v, res_spec.dc)
        if alerte:
            alertes_resolution.append(f"{nom_composant} ({alerte})")

    return {
        **metriques,
        "Fréq. Échantillonnage (Hz)": round(res_spec.fs, 1),
        "Durée (s)": round(res_spec.duree_s, 1),
        "cibles_v": amplitudes_v,
        "cibles_pct_dc": amplitudes_pct_dc,
        "Somme des cibles (indicatif)": float(sum(amplitudes_pct_dc.values())),
        "dc": res_spec.dc,
        "dt": res_spec.dt,
        "fs": res_spec.fs,
        "duree_s": res_spec.duree_s,
        "resolution_hz": res_spec.resolution_hz,
        "n_points": res_spec.n_points,
        "alertes_resolution": alertes_resolution,
        "spectre_freq": res_spec.freq,
        "spectre_amplitude_v": res_spec.amplitude_v,
        "spectre_amplitude_pct_dc": (
            res_spec.amplitude_v / abs(res_spec.dc) * 100.0
            if abs(res_spec.dc) > 1e-9
            else np.zeros_like(res_spec.amplitude_v)
        ),
    }


# =============================================================================
# GÉNÉRATION DE RAPPORTS (PDF / HTML)
# =============================================================================


def generer_pdf_rapport_complet(
    df_res: pd.DataFrame, resultats_bruts: list[dict], metrique_maitresse: str, unite_amplitude: str,
    estimateur: str, f_max: float,
) -> bytes:
    """Génère un rapport PDF multi-machines avec ReportLab."""
    if not HAS_REPORTLAB:
        raise RuntimeError("ReportLab non disponible.")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=25, leftMargin=25, topMargin=25, bottomMargin=25)
    elements = []

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Heading1"], fontSize=16,
        textColor=colors.HexColor("#1E3A8A"), spaceAfter=10, alignment=1,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleStyle", parent=styles["Normal"], fontSize=9.5,
        textColor=colors.HexColor("#4B5563"), spaceAfter=16, alignment=1,
    )
    heading_style = ParagraphStyle(
        "HeadingStyle", parent=styles["Heading2"], fontSize=12,
        textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyStyle", parent=styles["Normal"], fontSize=8.5,
        textColor=colors.HexColor("#1F2937"), spaceAfter=4,
    )
    caveat_style = ParagraphStyle(
        "CaveatStyle", parent=styles["Normal"], fontSize=7.5,
        textColor=colors.HexColor("#92400E"), spaceAfter=10,
    )

    elements.append(Paragraph("Rapport Global de Diagnostic Électromécanique", title_style))
    elements.append(Paragraph(f"Estimateur : {estimateur} | Bandes en % DC & Corrélation Défectivité", subtitle_style))
    elements.append(Paragraph(
        "Note méthodologique : signal issu de la tension moteur DC. Les énergies spectrales sont normalisées "
        "en % de la tension DC et intégrées jusqu'à la coupure commune choisie. Les systèmes sans "
        "défectivité renseignée sont exclus des calculs de corrélation (aucune imputation à zéro).",
        caveat_style,
    ))
    elements.append(Paragraph(f"Coupure commune : {f_max:g} Hz", body_style))

    elements.append(Paragraph("1. Synthèse du lot actif", heading_style))
    n_machines = len(df_res)
    elements.append(Paragraph(f"Nombre de systèmes actifs : <b>{n_machines}</b>", body_style))
    elements.append(Paragraph(f"Indicateur maître sélectionné : <b>{metrique_maitresse}</b>", body_style))

    if metrique_maitresse in df_res.columns and n_machines > 0:
        val_moy = df_res[metrique_maitresse].mean()
        val_max = df_res[metrique_maitresse].max()
        machine_max = df_res.loc[df_res[metrique_maitresse].idxmax(), "Système / Machine"]
        elements.append(Paragraph(f"• Moyenne du lot : <b>{val_moy:.4f}</b>", body_style))
        elements.append(Paragraph(f"• Maximum : <b>{val_max:.4f}</b> (<b>{machine_max}</b>)", body_style))

    elements.append(Spacer(1, 8))
    elements.append(Paragraph("2. Tableau Récapitulatif", heading_style))

    cols_a_afficher = [
        "Système / Machine", "Durée (s)", "RMS AC (% DC)",
        "RMS Bande <1 Hz (% DC)", "RMS Bande 1-10 Hz (% DC)", "RMS Bande 10 Hz-coupure (% DC)",
        "Niveau de défectivité",
    ]
    cols_pdf = [c for c in cols_a_afficher if c in df_res.columns]

    data_table = [cols_pdf]
    for _, row in df_res.iterrows():
        ligne_txt = []
        for c in cols_pdf:
            val = row[c]
            if pd.isna(val):
                ligne_txt.append("N/R")
            elif isinstance(val, float):
                ligne_txt.append(f"{val:.3f}")
            else:
                ligne_txt.append(str(val))
        data_table.append(ligne_txt)

    t = Table(data_table, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.5),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F3F4F6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
        ("FONTSIZE", (0, 1), (-1, -1), 7),
    ]))
    elements.append(t)

    cle_cibles = "cibles_pct_dc" if unite_amplitude == "% DC" else "cibles_v"
    for r in resultats_bruts:
        elements.append(PageBreak())
        nom_machine = r.get("nom", "Inconnu")
        elements.append(Paragraph(f"Fiche Machine : {nom_machine}", title_style))
        elements.append(Paragraph(
            f"Acquisition : fs = {r.get('fs', 0):.1f} Hz | Durée = {r.get('duree_s', 0):.1f} s | "
            f"Δf = {r.get('resolution_hz', 0):.4f} Hz",
            subtitle_style,
        ))

        fiche_metriques = [
            ["Indicateur", "Valeur"],
            ["Offset DC (V)", f"{r.get('Offset DC (V)', 0):.4f}"],
            ["RMS AC (% DC)", f"{r.get('RMS AC (% DC)', 0):.4f} %"],
            ["Peak-to-Peak (% DC)", f"{r.get('Peak-to-Peak (% DC)', 0):.4f} %"],
            ["RMS Bande <1 Hz (% DC)", f"{r.get('RMS Bande <1 Hz (% DC)', 0):.4f} %"],
            ["RMS Bande 1-10 Hz (% DC)", f"{r.get('RMS Bande 1-10 Hz (% DC)', 0):.4f} %"],
            ["RMS Bande 10 Hz-coupure (% DC)", f"{r.get('RMS Bande 10 Hz-coupure (% DC)', 0):.4f} %"],
            ["THD Harmonique 3.68 Hz (%)", f"{r.get('THD Harmonique 3.68 Hz (%)', 0):.2f} %"],
            ["Part Bruit Hors-Pic (%)", f"{r.get('Part Bruit Hors-Pic (%)', 0):.2f} %"],
            ["Facteur de Crête", f"{r.get('Crest Factor', 0):.3f}"],
            ["Kurtosis", f"{r.get('Kurtosis', 0):.3f}"],
        ]
        t_met = Table(fiche_metriques, repeatRows=1)
        t_met.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4B5563")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ]))
        elements.append(t_met)
        elements.append(Spacer(1, 10))

        cibles_data = [["Composante Cinématique", f"Amplitude ({unite_amplitude})"]]
        for comp, val in r.get(cle_cibles, {}).items():
            cibles_data.append([comp, f"{val:.5f}"])
        t_cib = Table(cibles_data, repeatRows=1)
        t_cib.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ]))
        elements.append(t_cib)

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


def generer_html_rapport_complet(
    df_res: pd.DataFrame, resultats_bruts: list[dict], metrique_maitresse: str, unite_amplitude: str,
    estimateur: str, f_max: float,
) -> str:
    """Génère un rapport HTML imprimable en PDF."""
    cle_cibles = "cibles_pct_dc" if unite_amplitude == "% DC" else "cibles_v"
    html = f"""<!DOCTYPE html>
    <html><head><meta charset="utf-8"><title>Rapport Global de Diagnostic Électromécanique</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 28px; color: #1F2937; }}
        h1 {{ color: #1E3A8A; text-align: center; }}
        h2 {{ color: #1E3A8A; border-bottom: 2px solid #1E3A8A; padding-bottom: 4px; margin-top: 24px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 10px 0 18px 0; font-size: 11px; }}
        th, td {{ border: 1px solid #D1D5DB; padding: 6px; text-align: center; }}
        th {{ background-color: #1E3A8A; color: white; }}
        tr:nth-child(even) {{ background-color: #F3F4F6; }}
        .caveat {{ background: #FFFBEB; border-left: 4px solid #B45309; padding: 10px; font-size: 12px; }}
        .page-break {{ page-break-before: always; }}
    </style></head><body>
    <h1>Rapport Global de Diagnostic Électromécanique</h1>
    <div class="caveat">
        Signal tension moteur DC — estimateur : {estimateur} ; énergies en % DC sur [0.02, {f_max:g} Hz].
        Aucune imputation à zéro des niveaux de défectivité manquants.
    </div>
    <h2>Tableau Synthétique ({len(df_res)} systèmes — tri : {metrique_maitresse})</h2>
    {df_res.to_html(index=False, na_rep="Non renseigné")}
    """
    for r in resultats_bruts:
        html += f"""<div class="page-break"></div>
        <h1>Fiche Machine : {r.get('nom', 'Inconnu')}</h1>
        <p>fs = {r.get('fs', 0):.1f} Hz | Durée = {r.get('duree_s', 0):.1f} s | Δf = {r.get('resolution_hz', 0):.4f} Hz</p>
        <table><tr><th>Composante</th><th>Amplitude ({unite_amplitude})</th></tr>"""
        for comp, val in r.get(cle_cibles, {}).items():
            html += f"<tr><td>{comp}</td><td>{val:.5f}</td></tr>"
        html += "</table>"
    html += "</body></html>"
    return html


# =============================================================================
# INTERFACE STREAMLIT (v2)
# =============================================================================

# Fréquences cinématiques de la chaîne d'entraînement
FREQS_CIBLES = {
    "Rotation lente 1 tr/min (0.0167 Hz)": 1.0 / 60.0,
    "Poulie / Courroie 50/15 (0.0556 Hz)": (1.0 / 60.0) * (50.0 / 15.0),
    "2nd étage réducteur 221 tr/min (3.68 Hz)": 3.68,
    "1er étage réducteur 740 tr/min (12.33 Hz)": 12.33,
    "Moteur / Commutation 820 tr/min (13.67 Hz)": 13.67,
}


def main() -> None:
    if "freqs_perso" not in st.session_state:
        st.session_state["freqs_perso"] = {}

    st.set_page_config(page_title="Diagnostic Électromécanique DC & Spectre", layout="wide")
    st.title("⚡ Diagnostic Électromécanique — Analyse Spectrale Welch & Défectivité")
    st.write(
        "Analyse standardisée de la tension moteur DC : estimation PSD de Welch "
        "(insensible aux écarts de durée d'enregistrement), énergies par bandes fréquentielles "
        "en `% DC` jusqu'à une coupure commune et corrélation sans biais d'imputation."
    )

    st.sidebar.caption("✅ Version active : v2.6")
    st.sidebar.header("⚙️ Paramètres Spectraux")

    mode_label = st.sidebar.radio(
        "Estimateur spectral :",
        [
            "Welch — Fenêtre fixe Hanning 50% overlap (Recommandé)",
            "FFT Hanning — Fenêtre pleine durée",
            "FFT Brute — Sans fenêtre (Ancien mode)",
        ],
        index=0,
    )
    mode_calcul = ModeSpectral.from_label_ui(mode_label)

    duree_welch_s = st.sidebar.slider(
        "Durée de fenêtre Welch (s) :",
        min_value=10.0,
        max_value=120.0,
        value=40.0,
        step=5.0,
        disabled=(mode_calcul != ModeSpectral.WELCH),
        help="Fixe la même résolution Δf = 1/T_fenêtre pour toutes les machines, même si un "
        "enregistrement dure 1200 s et un autre 130 s. Les raies très lentes (< 0.1 Hz "
        "ou < 2/T_fenêtre) sont extraites sur la durée complète.",
    )

    f_max_commune = st.sidebar.number_input(
        "Fréquence de coupure commune énergie (Hz) :",
        min_value=5.0,
        max_value=50.0,
        value=25.0,
        step=1.0,
        help="25 Hz correspond à la fréquence de Nyquist des acquisitions à dt = 20 ms (50 Hz). "
        "Borner l'intégration à 25 Hz évite de pénaliser/favoriser les fichiers acquis à 100 Hz.",
    )

    unite_label = st.sidebar.radio(
        "Unité de la colonne temps :",
        ["Millisecondes (ms)", "Secondes (s)"],
    )
    unite_temps = (
        UniteTemps.MILLISECONDES if unite_label.startswith("Millisecondes") else UniteTemps.SECONDES
    )

    st.sidebar.markdown("---")
    st.sidebar.header("📐 Normalisation")
    normaliser_dc = st.sidebar.checkbox("Normaliser les amplitudes en % de la tension DC", value=True)
    unite_amplitude = "% DC" if normaliser_dc else "V"

    st.sidebar.markdown("---")
    st.sidebar.header("🧩 Fréquences Cinématiques & Perso")
    with st.sidebar.form("form_ajout_freq_perso", clear_on_submit=True):
        nom_freq_perso = st.text_input("Nom du composant")
        valeur_freq_perso = st.number_input("Fréquence (Hz)", min_value=0.0, value=0.0, step=0.01, format="%.5f")
        if st.form_submit_button("➕ Ajouter"):
            if not nom_freq_perso.strip():
                st.sidebar.warning("Renseigne un nom pour ce composant.")
            elif valeur_freq_perso <= 0:
                st.sidebar.warning("La fréquence doit être > 0 Hz.")
            elif nom_freq_perso in FREQS_CIBLES or nom_freq_perso in st.session_state["freqs_perso"]:
                st.sidebar.warning("Ce nom existe déjà.")
            else:
                st.session_state["freqs_perso"][nom_freq_perso] = valeur_freq_perso
                st.rerun()

    if st.session_state["freqs_perso"]:
        st.sidebar.caption("Fréquences personnalisées actives :")
        for nom_perso, f_perso in list(st.session_state["freqs_perso"].items()):
            c1, c2 = st.sidebar.columns([4, 1])
            c1.write(f"• {nom_perso} ({f_perso:.4f} Hz)")
            if c2.button("🗑️", key=f"suppr_{nom_perso}"):
                del st.session_state["freqs_perso"][nom_perso]
                st.rerun()

    freqs_toutes = {**FREQS_CIBLES, **st.session_state["freqs_perso"]}

    st.sidebar.markdown("---")
    st.sidebar.header("➕ Composants de la Somme")
    composants_inclus_somme = [
        nom_comp for nom_comp in freqs_toutes
        if st.sidebar.checkbox(nom_comp, value=True, key=f"inclure_{nom_comp}")
    ]

    st.sidebar.markdown("---")
    st.sidebar.header("📊 Repères Visuels & Filtres")
    afficher_moyenne = st.sidebar.checkbox("Afficher la Moyenne du lot", value=True)
    afficher_seuil = st.sidebar.checkbox("Afficher Moyenne + 1σ", value=True)
    exclure_outliers_corr = st.sidebar.checkbox(
        "Écarter automatiquement les outliers extrêmes de défectivité (> Q3 + 3×IQR) en corrélation",
        value=False,
        help="Évite qu'une valeur très éloignée du reste du lot (> Q3 + 3×IQR) "
        "n'écrase à lui seul toute la régression linéaire Pearson.",
    )

    uploaded_file = st.sidebar.file_uploader("1. Importer le fichier signaux Excel (.xlsx)", type=["xlsx", "xls"])
    fichier_defectivite = st.sidebar.file_uploader(
        "2. Importer le journal de défectivité (CSV, optionnel)", type=["csv"], key="import_defectivite"
    )

    if uploaded_file is None:
        st.info("👈 Importe le fichier Excel des signaux moteurs (et optionnellement le CSV de défectivité) dans la barre latérale.")
        return

    resultats, erreurs = _analyser_fichier_cache_v26(
        uploaded_file.getvalue(),
        mode_calcul.value,
        unite_temps.value,
        json.dumps(freqs_toutes, sort_keys=True),
        float(duree_welch_s),
        float(f_max_commune),
    )

    if erreurs:
        with st.expander(
            f"⚠️ {len(erreurs)} onglet(s) ignoré(s) — cliquer pour voir le détail",
            expanded=(len(resultats) == 0),
        ):
            for err in erreurs:
                st.warning(err)

    if not resultats:
        st.error("Aucun onglet exploitable trouvé dans le classeur Excel.")
        return

    trop_lents = [r["nom"] for r in resultats if r["fs"] / 2 < f_max_commune * 0.999]
    if trop_lents:
        nyquist_min = min(r["fs"] / 2 for r in resultats)
        st.warning(
            f"⚠️ Bande non commune : la coupure ({f_max_commune:g} Hz) dépasse la fréquence de Nyquist de "
            f"{', '.join(trop_lents)}. Leurs énergies sont tronquées et non comparables. "
            f"Abaisse la coupure à {nyquist_min:.2f} Hz ou moins."
        )

    alertes_globales = {r["nom"]: r["alertes_resolution"] for r in resultats if r["alertes_resolution"]}
    if alertes_globales:
        with st.expander("ℹ️ Avertissements durée d'acquisition / résolution basse fréquence", expanded=False):
            st.caption(
                "Pour caractériser proprement la rotation lente à 1 tr/min (période 60 s), "
                "privilégier des enregistrements ≥ 300 à 600 s (5 à 10 tours complets)."
            )
            for nom, comps in alertes_globales.items():
                st.write(f"- **{nom}** : {'; '.join(comps)}")

    cle_cibles = "cibles_pct_dc" if normaliser_dc else "cibles_v"
    lignes = []
    for r in resultats:
        amps = r.get(cle_cibles, {})
        somme_sel = sum(val for comp, val in amps.items() if comp in composants_inclus_somme)
        ligne = {
            "Exclure": False,
            "Système / Machine": r["nom"],
            "Fréq. Échantillonnage (Hz)": r["Fréq. Échantillonnage (Hz)"],
            "Durée (s)": r["Durée (s)"],
            "Offset DC (V)": round(r["Offset DC (V)"], 4),
            "RMS AC (% DC)": round(r["RMS AC (% DC)"], 4),
            "Peak-to-Peak (% DC)": round(r["Peak-to-Peak (% DC)"], 4),
            "RMS Bande <1 Hz (% DC)": round(r["RMS Bande <1 Hz (% DC)"], 4),
            "RMS Bande 1-10 Hz (% DC)": round(r["RMS Bande 1-10 Hz (% DC)"], 4),
            "RMS Bande 10 Hz-coupure (% DC)": round(r["RMS Bande 10 Hz-coupure (% DC)"], 4),
            "RMS Total 0.02 Hz-coupure (% DC)": round(r["RMS Total 0.02 Hz-coupure (% DC)"], 4),
            "THD Harmonique 3.68 Hz (%)": round(r["THD Harmonique 3.68 Hz (%)"], 2),
            "Part Bruit Hors-Pic (%)": round(r["Part Bruit Hors-Pic (%)"], 2),
            "Crest Factor": round(r["Crest Factor"], 3),
            "Kurtosis": round(r["Kurtosis"], 3),
            "Skewness": round(r["Skewness"], 3),
            "Somme des cibles (indicatif)": round(somme_sel, 4),
        }
        for comp, val in amps.items():
            ligne[comp] = round(val, 5)
        lignes.append(ligne)

    df_res = pd.DataFrame(lignes)

    # Lecture du CSV de défectivité SANS imputation à 0 des absents !
    df_defect_importe = pd.DataFrame(columns=["Système / Machine", "Niveau de défectivité"])
    if fichier_defectivite is not None:
        cand = lire_journal_defectivite(fichier_defectivite.getvalue())
        if cand is None:
            st.error(
                "Journal de défectivité non lu : colonnes « Système / Machine » et "
                "« Niveau de défectivité » introuvables."
            )
        else:
            df_defect_importe = cand

    df_res = df_res.merge(df_defect_importe, on="Système / Machine", how="left")
    # Conversion numérique propre : les valeurs absentes restent NaN (et non 0.0 !)
    df_res["Niveau de défectivité"] = pd.to_numeric(
        df_res["Niveau de défectivité"].astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )

    st.subheader("📋 Tableau Synthétique — Indicateurs Électromécaniques Standardisés")
    st.caption(
        "💡 **Correction v2** : les onglets sans défectivité connue (ex. essais avant/après intervention) "
        "restent **vides (`None` / `NaN`)** et ne sont plus forcés à `0`. Tu peux saisir ou modifier une "
        "valeur directement dans la colonne **Niveau de défectivité**."
    )

    # Les saisies manuelles sont mémorisées par nom de machine, pour chaque fichier signaux
    saisies = st.session_state.setdefault("saisies", {}).setdefault(uploaded_file.name, {})
    for i, nom in enumerate(df_res["Système / Machine"]):
        for colonne, valeur in saisies.get(nom, {}).items():
            df_res.loc[i, colonne] = np.nan if valeur is None else valeur
    noms_lignes = df_res["Système / Machine"].tolist()

    def _memoriser_saisies() -> None:
        for i, modifs in st.session_state["editeur_tableau_v2"]["edited_rows"].items():
            saisies.setdefault(noms_lignes[int(i)], {}).update(modifs)

    colonnes_bloquees = [c for c in df_res.columns if c not in ("Niveau de défectivité", "Exclure")]
    df_res = st.data_editor(
        df_res,
        use_container_width=True,
        hide_index=True,
        disabled=colonnes_bloquees,
        column_config={
            "Exclure": st.column_config.CheckboxColumn(
                help="Exclut ce système des graphiques, corrélations et rapports."
            ),
            "Niveau de défectivité": st.column_config.NumberColumn(
                format="%.4f",
                help="Laisser vide si non mesuré (ne pas mettre 0 sauf si la défectivité réelle vaut 0).",
            ),
        },
        key="editeur_tableau_v2",
        on_change=_memoriser_saisies,
    )

    df_actif = df_res[~df_res["Exclure"]].reset_index(drop=True)
    if df_actif.empty:
        st.warning("Toutes les machines sont exclues. Décoche au moins une ligne.")
        return

    resultats_actifs = [r for r in resultats if r["nom"] in set(df_actif["Système / Machine"])]

    csv_defect_export = (
        df_res[["Système / Machine", "Niveau de défectivité"]]
        .dropna(subset=["Niveau de défectivité"])
        .to_csv(index=False)
        .encode("utf-8")
    )
    st.download_button(
        "💾 Exporter le journal de défectivité renseigné (CSV)",
        data=csv_defect_export,
        file_name="journal_defectivite_propre.csv",
        mime="text/csv",
    )

    metriques_disponibles = [
        "RMS AC (% DC)",
        "RMS Total 0.02 Hz-coupure (% DC)",
        "RMS Bande <1 Hz (% DC)",
        "RMS Bande 1-10 Hz (% DC)",
        "RMS Bande 10 Hz-coupure (% DC)",
        "THD Harmonique 3.68 Hz (%)",
        "Part Bruit Hors-Pic (%)",
        "Peak-to-Peak (% DC)",
        "Kurtosis",
        "Crest Factor",
        "Somme des cibles (indicatif)",
        "Offset DC (V)",
    ]
    metriques_existantes = [m for m in metriques_disponibles if m in df_actif.columns]
    cols_cibles = [col for col in freqs_toutes.keys() if col in df_actif.columns]

    df_melted = pd.melt(
        df_actif,
        id_vars=["Système / Machine"],
        value_vars=cols_cibles,
        var_name="Composante Cinématique",
        value_name=f"Amplitude ({unite_amplitude})",
    )

    st.markdown("---")
    st.subheader("📈 Visualisation & Diagnostic")

    c_g, c_d = st.columns(2)
    with c_g:
        metrique_maitresse = st.selectbox("Indicateur principal :", options=metriques_existantes, index=0)
    with c_d:
        sens_tri = st.radio(
            "Ordre de tri :", ["Du plus faible au plus fort", "Du plus fort au plus faible"], horizontal=True
        )
    asc = sens_tri.startswith("Du plus faible")
    ordre_sys = df_actif.sort_values(by=metrique_maitresse, ascending=asc)["Système / Machine"].tolist()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        f"📊 Classement ({metrique_maitresse})",
        "📶 Bandes d'Énergie & Cibles",
        "🔍 Focus par Composant",
        "🔗 Corrélation Défectivité (Sans Biais)",
        "🔎 Spectres & Recherche de Pics",
    ])

    with tab1:
        df_tab1 = df_actif.copy()
        df_tab1["Statut Défectivité"] = np.where(
            df_tab1["Niveau de défectivité"].notna(),
            "Système évalué (défectivité connue)",
            "Essai / Intervention (en attente résultat)",
        )
        fig_global = px.bar(
            df_tab1,
            x="Système / Machine",
            y=metrique_maitresse,
            title=f"Classement du parc & positionnement des essais — {metrique_maitresse}",
            text_auto=".3f",
            category_orders={"Système / Machine": ordre_sys},
            color="Statut Défectivité",
            color_discrete_map={
                "Système évalué (défectivité connue)": "#1E3A8A",
                "Essai / Intervention (en attente résultat)": "#D97706",
            },
        )
        # Moyenne et écart-type calculés sur les systèmes de référence (ou sur tout le lot si aucun DEF)
        serie_ref_stats = (
            df_tab1.loc[df_tab1["Niveau de défectivité"].notna(), metrique_maitresse]
            if df_tab1["Niveau de défectivité"].notna().any()
            else df_tab1[metrique_maitresse]
        )
        val_moy = serie_ref_stats.mean()
        val_std = serie_ref_stats.std()
        if afficher_moyenne and not pd.isna(val_moy):
            fig_global.add_hline(
                y=val_moy, line_dash="dash", line_color="blue",
                annotation_text=f"Moyenne parc évalué: {val_moy:.3f}",
            )
        if afficher_seuil and not pd.isna(val_std):
            fig_global.add_hline(
                y=val_moy + val_std, line_dash="dot", line_color="orange",
                annotation_text=f"Moy+1σ: {val_moy + val_std:.3f}",
            )
        st.plotly_chart(fig_global, use_container_width=True)

    with tab2:
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            cols_bandes = [
                "RMS Bande <1 Hz (% DC)",
                "RMS Bande 1-10 Hz (% DC)",
                "RMS Bande 10 Hz-coupure (% DC)",
            ]
            df_bandes = pd.melt(
                df_actif,
                id_vars=["Système / Machine"],
                value_vars=cols_bandes,
                var_name="Bande Fréquentielle",
                value_name="Énergie RMS (% DC)",
            )
            ordre_bandes = (
                df_actif.sort_values("RMS Total 0.02 Hz-coupure (% DC)", ascending=asc)["Système / Machine"].tolist()
            )
            fig_bandes = px.bar(
                df_bandes,
                x="Système / Machine",
                y="Énergie RMS (% DC)",
                color="Bande Fréquentielle",
                barmode="group",
                category_orders={"Système / Machine": ordre_bandes},
                title=f"Répartition de l'énergie RMS par bande physique (0.02 – {f_max_commune:g} Hz)",
            )
            st.plotly_chart(fig_bandes, use_container_width=True)

        with col_b2:
            if not df_melted.empty:
                ordre_stack = (
                    df_melted.groupby("Système / Machine")[f"Amplitude ({unite_amplitude})"]
                    .sum()
                    .sort_values(ascending=asc)
                    .index.tolist()
                )
                fig_stack = px.bar(
                    df_melted,
                    x="Système / Machine",
                    y=f"Amplitude ({unite_amplitude})",
                    color="Composante Cinématique",
                    barmode="stack",
                    category_orders={"Système / Machine": ordre_stack},
                    title="Amplitudes aux fréquences cinématiques cibles",
                )
                st.plotly_chart(fig_stack, use_container_width=True)

    with tab3:
        comp_sel = st.selectbox("Composante cinématique à inspecter :", options=cols_cibles)
        if comp_sel:
            df_f = df_melted[df_melted["Composante Cinématique"] == comp_sel].sort_values(
                by=f"Amplitude ({unite_amplitude})", ascending=asc
            )
            fig_c = px.bar(
                df_f,
                x="Système / Machine",
                y=f"Amplitude ({unite_amplitude})",
                title=f"Amplitude spectrale — {comp_sel}",
                text_auto=".4f",
            )
            st.plotly_chart(fig_c, use_container_width=True)

    # Préparation du sous-ensemble valide pour les corrélations (tab4 et tab5)
    df_corr_base = df_actif.dropna(subset=["Niveau de défectivité"]).copy()
    outliers_ecartes: list[str] = []
    if exclure_outliers_corr and len(df_corr_base) >= 5:
        q1 = df_corr_base["Niveau de défectivité"].quantile(0.25)
        q3 = df_corr_base["Niveau de défectivité"].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            seuil_haut = q3 + 3.0 * iqr
            masque_out = df_corr_base["Niveau de défectivité"] > seuil_haut
            outliers_ecartes = df_corr_base.loc[masque_out, "Système / Machine"].tolist()
            df_corr_base = df_corr_base[~masque_out].reset_index(drop=True)

    sans_def = df_actif.loc[df_actif["Niveau de défectivité"].isna(), "Système / Machine"].tolist()

    with tab4:
        st.markdown("#### Corrélation avec la Défectivité Terrain (uniquement sur systèmes renseignés)")
        if sans_def:
            st.info(
                f"ℹ️ **{len(sans_def)} essai(s) en attente de défectivité** (exclus du calcul de r/ρ pour éviter tout biais, mais **positionnés en orange sur les graphiques et comparés Avant/Après ci-dessous**) : "
                f"{', '.join(sans_def)}."
            )
        if outliers_ecartes:
            st.warning(
                f"⚠️ **Outlier(s) extrême(s) (> Q3 + 3×IQR) écarté(s)** de la régression : "
                f"{', '.join(outliers_ecartes)} (désactive l'option dans la barre latérale pour les inclure)."
            )

        if len(df_corr_base) < 4 or df_corr_base["Niveau de défectivité"].nunique() <= 1:
            st.warning("Il faut au moins 4 systèmes avec des niveaux de défectivité renseignés et distincts.")
        else:
            cols_ind = [
                c for c in df_corr_base.columns
                if c not in ("Système / Machine", "Niveau de défectivité", "Exclure", "Fréq. Échantillonnage (Hz)", "Durée (s)")
                and pd.api.types.is_numeric_dtype(df_corr_base[c])
            ]
            y_def = df_corr_base["Niveau de défectivité"].to_numpy(dtype=float)
            lignes_stats = []
            for col in cols_ind:
                x_val = df_corr_base[col].to_numpy(dtype=float)
                if np.std(x_val) < 1e-12:
                    continue
                rp, pp = pearsonr(x_val, y_def)
                rs, ps = spearmanr(x_val, y_def)
                lignes_stats.append({
                    "Indicateur": col,
                    "Pearson r": round(float(rp), 3),
                    "p-value Pearson": round(float(pp), 4),
                    "Spearman ρ": round(float(rs), 3),
                    "p-value Spearman": round(float(ps), 4),
                    "_pp": float(pp),
                    "_ps": float(ps),
                })

            df_stats_corr = pd.DataFrame(lignes_stats)
            qp = corriger_bh(df_stats_corr.pop("_pp").to_numpy())
            qs = corriger_bh(df_stats_corr.pop("_ps").to_numpy())
            df_stats_corr["q Pearson (BH)"] = qp.round(4)
            df_stats_corr["q Spearman (BH)"] = qs.round(4)
            df_stats_corr["Significatif après correction (q < 0.05)"] = np.select(
                [(qp < 0.05) & (qs < 0.05), (qp < 0.05) | (qs < 0.05)], ["✅ Oui", "⚠️ Partiel"], "❌ Non"
            )
            df_stats_corr = df_stats_corr.sort_values(
                by="Spearman ρ", key=lambda s: s.abs(), ascending=False
            ).reset_index(drop=True)

            df_corr_melt = df_stats_corr.melt(
                id_vars="Indicateur",
                value_vars=["Pearson r", "Spearman ρ"],
                var_name="Méthode",
                value_name="Coefficient",
            )
            fig_bar_corr = px.bar(
                df_corr_melt,
                x="Coefficient",
                y="Indicateur",
                color="Méthode",
                barmode="group",
                orientation="h",
                range_x=[-1, 1],
                title=f"Corrélations sur n = {len(df_corr_base)} machines réelles (tri par |Spearman|)",
            )
            fig_bar_corr.update_layout(
                yaxis={"categoryorder": "array", "categoryarray": df_stats_corr["Indicateur"][::-1].tolist()}
            )
            st.plotly_chart(fig_bar_corr, use_container_width=True)
            st.dataframe(df_stats_corr, use_container_width=True, hide_index=True)

            ind_focus = st.selectbox("Inspecter le nuage de points & le positionnement des essais pour :", options=df_stats_corr["Indicateur"].tolist())
            row_f = df_stats_corr[df_stats_corr["Indicateur"] == ind_focus].iloc[0]

            df_essais = df_actif[df_actif["Niveau de défectivité"].isna()].copy()
            noms_evalues_tous = df_actif.loc[df_actif["Niveau de défectivité"].notna(), "Système / Machine"].tolist()
            def_par_systeme = dict(
                zip(
                    df_actif.loc[df_actif["Niveau de défectivité"].notna(), "Système / Machine"],
                    df_actif.loc[df_actif["Niveau de défectivité"].notna(), "Niveau de défectivité"],
                )
            )
            ind_par_systeme = dict(zip(df_actif["Système / Machine"], df_actif[ind_focus]))

            afficher_essais_scatter = True
            if not df_essais.empty:
                afficher_essais_scatter = st.checkbox(
                    "Positionner visuellement les onglets d'essais/interventions sur les graphiques (sans modifier le calcul de corrélation)",
                    value=True,
                )

            cs1, cs2 = st.columns(2)
            with cs1:
                fig_sc1 = px.scatter(
                    df_corr_base,
                    x="Niveau de défectivité",
                    y=ind_focus,
                    text="Système / Machine",
                    title=f"Valeurs brutes (Pearson r = {row_f['Pearson r']:.3f}, p = {row_f['p-value Pearson']:.3f})",
                )
                fig_sc1.data[0].name = "Systèmes évalués"
                fig_sc1.data[0].showlegend = True
                fig_sc1.data[0].marker.update(size=9, color="#1E3A8A")

                xv = df_corr_base["Niveau de défectivité"].to_numpy(dtype=float)
                yv = df_corr_base[ind_focus].to_numpy(dtype=float)
                pente, ordonnee = np.polyfit(xv, yv, 1)
                x_line = np.linspace(xv.min(), xv.max(), 50)
                fig_sc1.add_scatter(
                    x=x_line, y=pente * x_line + ordonnee, mode="lines",
                    name="Régression OLS", line=dict(color="#2563EB", width=2),
                )

                # Positionnement visuel des essais sans défectivité :
                # - s'ils sont rattachés à une machine de référence (ex. préfixe commun), on les place
                #   à l'abscisse X de cette machine de référence avec une flèche verticale Avant -> Après !
                # - sinon, on trace leur niveau horizontal Y sur toute la largeur du parc.
                if afficher_essais_scatter and not df_essais.empty:
                    essais_x, essais_y, essais_txt = [], [], []
                    for _, r_ess in df_essais.iterrows():
                        nom_e = str(r_ess["Système / Machine"])
                        val_y = float(r_ess[ind_focus])
                        parent = trouver_systeme_reference(nom_e, noms_evalues_tous)
                        # Ligne horizontale repérant le niveau de l'essai par rapport à tout le parc
                        fig_sc1.add_hline(
                            y=val_y, line_dash="dot", line_color="#D97706", opacity=0.45,
                        )
                        if parent is not None and parent in def_par_systeme:
                            x_ref = float(def_par_systeme[parent])
                            y_ref = float(ind_par_systeme[parent])
                            essais_x.append(x_ref)
                            essais_y.append(val_y)
                            essais_txt.append(f"{nom_e}")
                            # Segment vertical reliant l'état initial de la machine à l'essai
                            if parent in set(df_corr_base["Système / Machine"]):
                                fig_sc1.add_scatter(
                                    x=[x_ref, x_ref],
                                    y=[y_ref, val_y],
                                    mode="lines",
                                    line=dict(color="#D97706", width=1.5, dash="dash"),
                                    showlegend=False,
                                    hoverinfo="skip",
                                )
                    if essais_x:
                        fig_sc1.add_scatter(
                            x=essais_x,
                            y=essais_y,
                            mode="markers+text",
                            text=essais_txt,
                            textposition="bottom left",
                            marker=dict(color="#D97706", size=11, symbol="diamond"),
                            name="Essais / Interventions (hors calcul r)",
                        )

                fig_sc1.update_traces(textposition="top center", selector=dict(name="Systèmes évalués"))
                st.plotly_chart(fig_sc1, use_container_width=True)

            with cs2:
                df_rg = pd.DataFrame({
                    "Système / Machine": df_corr_base["Système / Machine"],
                    "Rang Défectivité": rankdata(df_corr_base["Niveau de défectivité"]),
                    f"Rang {ind_focus}": rankdata(df_corr_base[ind_focus]),
                })
                fig_sc2 = px.scatter(
                    df_rg,
                    x="Rang Défectivité",
                    y=f"Rang {ind_focus}",
                    text="Système / Machine",
                    title=f"Rangs monotones (Spearman ρ = {row_f['Spearman ρ']:.3f}, p = {row_f['p-value Spearman']:.3f})",
                )
                fig_sc2.data[0].name = "Systèmes évalués"
                fig_sc2.data[0].showlegend = True
                fig_sc2.data[0].marker.update(size=9, color="#1E3A8A")

                xr = df_rg["Rang Défectivité"].to_numpy(dtype=float)
                yr = df_rg[f"Rang {ind_focus}"].to_numpy(dtype=float)
                pr, or_ = np.polyfit(xr, yr, 1)
                xl_r = np.linspace(xr.min(), xr.max(), 50)
                fig_sc2.add_scatter(
                    x=xl_r, y=pr * xl_r + or_, mode="lines",
                    name="Tendance rangs", line=dict(color="#2563EB", width=2),
                )

                if afficher_essais_scatter and not df_essais.empty:
                    rang_def_map = dict(zip(df_rg["Système / Machine"], df_rg["Rang Défectivité"]))
                    valeurs_y_ref_triees = np.sort(yv)
                    rg_x, rg_y, rg_txt = [], [], []
                    for _, r_ess in df_essais.iterrows():
                        nom_e = str(r_ess["Système / Machine"])
                        val_y = float(r_ess[ind_focus])
                        # Rang équivalent interpolé parmi les machines évaluées (de 1 à N)
                        rang_y_eq = float(np.interp(val_y, valeurs_y_ref_triees, np.linspace(1.0, len(yv), len(yv))))
                        parent = trouver_systeme_reference(nom_e, list(rang_def_map.keys()))
                        fig_sc2.add_hline(y=rang_y_eq, line_dash="dot", line_color="#D97706", opacity=0.45)
                        if parent is not None:
                            x_r_ref = float(rang_def_map[parent])
                            y_r_ref = float(df_rg.loc[df_rg["Système / Machine"] == parent, f"Rang {ind_focus}"].iloc[0])
                            rg_x.append(x_r_ref)
                            rg_y.append(rang_y_eq)
                            rg_txt.append(nom_e)
                            fig_sc2.add_scatter(
                                x=[x_r_ref, x_r_ref],
                                y=[y_r_ref, rang_y_eq],
                                mode="lines",
                                line=dict(color="#D97706", width=1.5, dash="dash"),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                    if rg_x:
                        fig_sc2.add_scatter(
                            x=rg_x,
                            y=rg_y,
                            mode="markers+text",
                            text=rg_txt,
                            textposition="bottom left",
                            marker=dict(color="#D97706", size=11, symbol="diamond"),
                            name="Essais / Interventions (rang équivalent)",
                        )

                fig_sc2.update_traces(textposition="top center", selector=dict(name="Systèmes évalués"))
                st.plotly_chart(fig_sc2, use_container_width=True)

            # -----------------------------------------------------------------
            # TABLEAU & GRAPHIQUE DÉDIÉS : EFFET DES INTERVENTIONS AVANT / APRÈS
            # -----------------------------------------------------------------
            if not df_essais.empty:
                st.markdown("---")
                st.markdown("#### 🛠️ Positionnement & Effet des Interventions (systèmes en attente de défectivité)")
                st.caption(
                    "Chaque essai sans défectivité est automatiquement comparé à son **système de référence** "
                    "(détecté par préfixe commun, modifiable ci-dessous) ainsi qu'à la **médiane du parc évalué**. "
                    "Cela permet de visualiser immédiatement l'effet mécanique d'une intervention avant le retour "
                    "des mesures de défectivité, sans biaiser les corrélations."
                )

                moy_parc = float(df_corr_base[ind_focus].mean())
                med_parc = float(df_corr_base[ind_focus].median())
                lignes_interv = []
                familles_a_tracer: set[str] = set()

                for _, r_ess in df_essais.iterrows():
                    nom_e = str(r_ess["Système / Machine"])
                    val_e = float(r_ess[ind_focus])
                    parent = trouver_systeme_reference(nom_e, df_actif["Système / Machine"].tolist())
                    # Percentile équivalent au sein du parc évalué
                    pct_parc = float(np.mean(yv <= val_e) * 100.0)

                    if parent is not None and parent in ind_par_systeme:
                        val_ref = float(ind_par_systeme[parent])
                        delta_abs = val_e - val_ref
                        delta_pct = (delta_abs / abs(val_ref) * 100.0) if abs(val_ref) > 1e-9 else 0.0
                        def_init = def_par_systeme.get(parent, float("nan"))
                        familles_a_tracer.add(parent)
                        familles_a_tracer.add(nom_e)
                        lignes_interv.append({
                            "Essai / Intervention": nom_e,
                            "Système de référence": parent,
                            "Défectivité initiale réf.": round(float(def_init), 3) if not pd.isna(def_init) else None,
                            f"{ind_focus} (Réf.)": round(val_ref, 4),
                            f"{ind_focus} (Essai)": round(val_e, 4),
                            "Évolution vs Réf. (%)": f"{delta_pct:+.1f} %",
                            "Écart vs Médiane parc (%)": f"{((val_e - med_parc) / abs(med_parc) * 100.0) if abs(med_parc) > 1e-9 else 0.0:+.1f} %",
                            "Position dans le parc évalué": f"Percentile {pct_parc:.0f}% (médiane={med_parc:.3f}, moy={moy_parc:.3f})",
                        })
                    else:
                        familles_a_tracer.add(nom_e)
                        lignes_interv.append({
                            "Essai / Intervention": nom_e,
                            "Système de référence": "Non détecté",
                            "Défectivité initiale réf.": None,
                            f"{ind_focus} (Réf.)": None,
                            f"{ind_focus} (Essai)": round(val_e, 4),
                            "Évolution vs Réf. (%)": "N/A",
                            "Écart vs Médiane parc (%)": f"{((val_e - med_parc) / abs(med_parc) * 100.0) if abs(med_parc) > 1e-9 else 0.0:+.1f} %",
                            "Position dans le parc évalué": f"Percentile {pct_parc:.0f}% (médiane={med_parc:.3f}, moy={moy_parc:.3f})",
                        })

                df_interv = pd.DataFrame(lignes_interv)
                st.dataframe(df_interv, use_container_width=True, hide_index=True)

                # Graphique comparatif Avant / Après regroupé par machine de référence
                df_comp_fam = df_actif[df_actif["Système / Machine"].isin(familles_a_tracer)].copy()
                if not df_comp_fam.empty:
                    df_comp_fam["Famille"] = df_comp_fam["Système / Machine"].apply(
                        lambda n: trouver_systeme_reference(str(n), df_actif["Système / Machine"].tolist()) or str(n)
                    )
                    df_comp_fam["État"] = np.where(
                        df_comp_fam["Niveau de défectivité"].notna(),
                        "État de référence (évalué)",
                        "Essai / Intervention",
                    )
                    df_comp_fam = df_comp_fam.sort_values(["Famille", "État", "Système / Machine"])
                    fig_interv = px.bar(
                        df_comp_fam,
                        x="Système / Machine",
                        y=ind_focus,
                        color="État",
                        facet_col="Famille",
                        text_auto=".3f",
                        color_discrete_map={
                            "État de référence (évalué)": "#1E3A8A",
                            "Essai / Intervention": "#D97706",
                        },
                        title=f"Comparaison directe Avant / Après par système — {ind_focus}",
                    )
                    fig_interv.update_xaxes(matches=None, showticklabels=True)
                    fig_interv.add_hline(
                        y=med_parc, line_dash="dash", line_color="#059669",
                        annotation_text=f"Médiane parc: {med_parc:.3f}",
                    )
                    st.plotly_chart(fig_interv, use_container_width=True)

    with tab5:
        st.markdown("#### Comparaison Multi-Spectres (Avant / Après intervention ou inter-machines)")
        noms_sys = [r["nom"] for r in resultats_actifs]
        selection_multi = st.multiselect(
            "Superposer les spectres de plusieurs systèmes :",
            options=noms_sys,
            default=noms_sys[: min(3, len(noms_sys))],
        )
        echelle_log = st.checkbox("Échelle logarithmique en amplitude", value=True)

        if selection_multi:
            lignes_spec = []
            cle_sp = "spectre_amplitude_pct_dc" if normaliser_dc else "spectre_amplitude_v"
            for nom_s in selection_multi:
                r_s = next(r for r in resultats_actifs if r["nom"] == nom_s)
                mask_f = (r_s["spectre_freq"] >= 0.01) & (r_s["spectre_freq"] <= f_max_commune)
                df_sp_tmp = pd.DataFrame({
                    "Fréquence (Hz)": r_s["spectre_freq"][mask_f],
                    f"Amplitude ({unite_amplitude})": np.maximum(1e-6, r_s[cle_sp][mask_f]),
                    "Système": nom_s,
                })
                lignes_spec.append(df_sp_tmp)
            df_sp_all = pd.concat(lignes_spec, ignore_index=True)
            fig_multi = px.line(
                df_sp_all,
                x="Fréquence (Hz)",
                y=f"Amplitude ({unite_amplitude})",
                color="Système",
                log_y=echelle_log,
                title=f"Superposition spectrale sur [0.01 – {f_max_commune:.0f} Hz]",
            )
            for f_rep in freqs_toutes.values():
                if f_rep <= f_max_commune:
                    fig_multi.add_vline(x=f_rep, line_dash="dot", line_color="gray", opacity=0.45)
            st.plotly_chart(fig_multi, use_container_width=True)

        st.markdown("---")
        st.markdown("#### Détection automatique des pics dominants (système individuel)")
        sys_focus = st.selectbox("Système à inspecter :", options=noms_sys, key="sel_pic_v2")
        r_foc = next(r for r in resultats_actifs if r["nom"] == sys_focus)
        freq_sp = r_foc["spectre_freq"]
        amp_sp = r_foc["spectre_amplitude_pct_dc"] if normaliser_dc else r_foc["spectre_amplitude_v"]

        cp1, cp2 = st.columns(2)
        with cp1:
            seuil_pic = st.number_input(f"Seuil minimal ({unite_amplitude})", min_value=0.0, value=0.05, step=0.01)
        with cp2:
            sep_hz = st.number_input(
                "Séparation minimale entre pics (Hz)",
                min_value=0.01,
                value=max(r_foc["resolution_hz"] * 3, 0.10),
                step=0.05,
            )

        dist_pts = max(1, int(round(sep_hz / r_foc["resolution_hz"])))
        idx_pics, _ = find_peaks(amp_sp, height=(seuil_pic if seuil_pic > 0 else None), distance=dist_pts)
        if len(idx_pics) == 0:
            st.info("Aucun pic au-dessus du seuil.")
        else:
            rows_p = []
            for idx in idx_pics:
                fv = float(freq_sp[idx])
                av = float(amp_sp[idx])
                nom_pr, ec = identifier_frequence_cible_proche(fv, freqs_toutes)
                rows_p.append({
                    "Fréquence (Hz)": round(fv, 4),
                    f"Amplitude ({unite_amplitude})": round(av, 5),
                    "Identification cinématique": f"≈ {nom_pr} ({ec*100:.1f}%)" if nom_pr else "Non répertoriée",
                })
            df_p = pd.DataFrame(rows_p).sort_values(by=f"Amplitude ({unite_amplitude})", ascending=False).head(25)
            st.dataframe(df_p, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### 🧭 Spectre de Corrélation Multi-Machines (sans biais d'imputation)")
        if len(df_corr_base) < 5:
            st.info("Au moins 5 machines avec défectivité renseignée sont nécessaires pour le spectre de corrélation.")
        else:
            res_map = {r["nom"]: r for r in resultats_actifs}
            cle_sp = "spectre_amplitude_pct_dc" if normaliser_dc else "spectre_amplitude_v"
            noms_corr = df_corr_base["Système / Machine"].tolist()
            spectres_ord = [(res_map[n]["spectre_freq"], res_map[n][cle_sp]) for n in noms_corr]
            def_ord = df_corr_base["Niveau de défectivité"].to_numpy(dtype=float)

            f_nyq_min = min(float(f.max()) for f, _ in spectres_ord)
            f_hi_corr = min(float(f_max_commune), f_nyq_min)
            res_min = min(res_map[n]["resolution_hz"] for n in noms_corr)

            freq_grid, p_arr, s_arr = calculer_spectre_correlation(
                spectres_ord, def_ord, max(0.02, res_min), f_hi_corr, 1200
            )
            fig_cs = px.line(
                x=freq_grid,
                y=p_arr,
                labels={"x": "Fréquence (Hz)", "y": "Coefficient de corrélation"},
                title=f"Spectre de corrélation sur n = {len(df_corr_base)} machines réelles (0.02 – {f_hi_corr:.1f} Hz)",
            )
            fig_cs.data[0].name = "Pearson r"
            fig_cs.data[0].showlegend = True
            fig_cs.add_scatter(x=freq_grid, y=s_arr, mode="lines", name="Spearman ρ", line=dict(dash="dot"))
            fig_cs.add_hline(y=0, line_color="gray", opacity=0.4)
            seuil_perm = seuil_permutation_spearman(spectres_ord, def_ord, freq_grid)
            for y_s in (seuil_perm, -seuil_perm):
                fig_cs.add_hline(y=y_s, line_dash="dash", line_color="red", opacity=0.6)
            st.caption(
                f"Traits rouges : |ρ| = {seuil_perm:.2f}, seuil à 95 % par permutations sur l'ensemble des "
                "fréquences. En dessous, un pic de ρ est compatible avec le hasard."
            )
            st.plotly_chart(fig_cs, use_container_width=True)

            # Candidats cohérents (Pearson & Spearman > 0.5 ou < -0.5 + pic physique présent sur >= 40% du parc)
            pas_g = freq_grid[1] - freq_grid[0]
            idx_cand, _ = find_peaks(np.abs(s_arr), height=0.55, distance=max(1, int(0.15 / pas_g)))
            lignes_cand = []
            for idx in idx_cand:
                fv = float(freq_grid[idx])
                pv, sv = float(p_arr[idx]), float(s_arr[idx])
                pres = proportion_machines_avec_pic(spectres_ord, fv, max(res_min * 2, 0.05), 2.5)
                if pres >= 30.0 and (pv * sv > 0):
                    nom_pr, ec = identifier_frequence_cible_proche(fv, freqs_toutes)
                    lignes_cand.append({
                        "Fréquence (Hz)": round(fv, 4),
                        "Spearman ρ": round(sv, 3),
                        "Pearson r": round(pv, 3),
                        "Machines avec vrai pic (%)": round(pres, 1),
                        "Dépasse le seuil permutations": "✅" if abs(sv) > seuil_perm else "❌",
                        "Cinématique proche": f"≈ {nom_pr} ({ec*100:.1f}%)" if nom_pr else "Aucune",
                    })
            if lignes_cand:
                st.dataframe(
                    pd.DataFrame(lignes_cand).sort_values("Spearman ρ", key=lambda s: s.abs(), ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Aucune raie physique présente sur ≥ 30 % du parc ne dépasse |Spearman| ≥ 0.55.")

    st.markdown("---")
    st.subheader("📥 Exportation")
    ce1, ce2 = st.columns(2)
    with ce1:
        st.download_button(
            "📥 Télécharger le tableau synthétique (CSV)",
            data=df_actif.to_csv(index=False).encode("utf-8"),
            file_name="synthese_diagnostic_electromecanique.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ce2:
        if not st.checkbox("Préparer le rapport complet"):
            pass
        elif HAS_REPORTLAB:
            pdf_b = generer_pdf_rapport_complet(
                df_actif, resultats_actifs, metrique_maitresse, unite_amplitude, mode_label, f_max_commune
            )
            st.download_button(
                "📄 Télécharger le Rapport Complet (PDF)",
                data=pdf_b,
                file_name="rapport_diagnostic_electromecanique.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            html_s = generer_html_rapport_complet(
                df_actif, resultats_actifs, metrique_maitresse, unite_amplitude, mode_label, f_max_commune
            )
            st.download_button(
                "📄 Télécharger le Rapport Complet (HTML)",
                data=html_s.encode("utf-8"),
                file_name="rapport_diagnostic_electromecanique.html",
                mime="text/html",
                use_container_width=True,
            )


@st.cache_data(show_spinner=False)
def _analyser_fichier_cache_v26(
    file_bytes: bytes,
    mode_value: str,
    unite_value: str,
    freqs_json: str,
    duree_welch_s: float,
    f_max_commune: float,
) -> tuple[list[dict], list[str]]:
    mode = ModeSpectral(mode_value)
    unite = UniteTemps(unite_value)
    freqs_cibles = json.loads(freqs_json)

    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    resultats = []
    erreurs = []

    for nom_onglet in xls.sheet_names:
        try:
            df = lire_onglet(xls, nom_onglet)
            res = analyser_systeme(
                df=df,
                col_temps=df.columns[0],
                col_signal=df.columns[1],
                mode=mode,
                freqs_cibles=freqs_cibles,
                unite_temps=unite,
                duree_fenetre_welch_s=duree_welch_s,
                f_max_commune=f_max_commune,
            )
            resultats.append({"nom": nom_onglet, **res})
        except Exception as exc:
            erreurs.append(f"Onglet '{nom_onglet}' : {exc}")

    return resultats, erreurs


if __name__ == "__main__":
    main()
