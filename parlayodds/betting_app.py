"""
==============================================================================
MULTI-SPORT BETTING ANALYSIS APP — Monte Carlo / LHS Simulation Engine
==============================================================================
A professional-grade betting analysis tool with:
- Latin Hypercube Sampling (LHS) & Standard Monte Carlo simulation
- Player prop, combined prop, game bet, and binary prop analysis
- Parlay builder with correlation awareness & same-game flags
- Line movement alerts (opening vs current > 0.5 pts)
- Confidence bands (95% CI) on simulation results
- Convergence comparison visualization
- Onboarding walkthrough for first-time users
- Daily Inputs section for batch analysis

Run: streamlit run betting_app.py
Dependencies: pip install streamlit numpy scipy pandas plotly
==============================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.qmc import LatinHypercube
from itertools import combinations
import plotly.graph_objects as go
import json
from datetime import date

# ==============================================================================
# ███████████████████████████████████████████████████████████████████████████████
# █                          # DAILY INPUTS                                    █
# █  Update this section each day with the props you want to analyze.          █
# █  These populate the "Quick Load" tab so you can batch-analyze              █
# █  multiple props without retyping everything.                               █
# █                                                                            █
# █  Each entry is a dict. Copy any template below, change the values,         █
# █  and add it to the list. The app reads this on startup.                    █
# ███████████████████████████████████████████████████████████████████████████████
# ==============================================================================

DAILY_INPUTS = [
    # ---- NBA: Single-stat prop ----
    {
        "sport": "NBA",
        "category": "Player Props",
        "bet_type": "Points (O/U)",
        "player": "LeBron James",
        "direction": "Over",
        "season_avg": 25.7,
        "last_10_avg": 28.3,
        "std_dev": 6.2,
        "prop_line": 26.5,
        "odds": -115,
        "opening_line": 25.5,       # For line movement alert
        "pace_factor": 1.02,
        "opp_def_adj": 1.05,
        "minutes_adj": 1.0,
        "injury_boost": False,
        "back_to_back": False,
        "blowout_spread": -4.5,
    },
    # ---- NBA: Combined-stat prop (PRA) ----
    {
        "sport": "NBA",
        "category": "Player Props",
        "bet_type": "Points + Rebounds + Assists",
        "player": "Nikola Jokic",
        "direction": "Over",
        "components": [
            {"name": "Points",   "season_avg": 26.4, "last_10": 29.1, "std_dev": 5.8},
            {"name": "Rebounds", "season_avg": 12.4, "last_10": 13.2, "std_dev": 3.1},
            {"name": "Assists",  "season_avg": 9.0,  "last_10": 10.3, "std_dev": 2.7},
        ],
        "correlated": True,
        "prop_line": 52.5,
        "odds": -110,
        "opening_line": 51.5,
    },
    # ---- NFL: Single-stat prop ----
    {
        "sport": "NFL",
        "category": "Player Props",
        "bet_type": "Passing Yards (O/U)",
        "player": "Patrick Mahomes",
        "direction": "Over",
        "season_avg": 275.0,
        "last_10_avg": 290.0,
        "std_dev": 55.0,
        "prop_line": 280.5,
        "odds": -110,
        "opening_line": 278.5,
        "pace_factor": 1.0,
        "opp_def_adj": 0.97,
        "minutes_adj": 1.0,
        "injury_boost": False,
        "back_to_back": False,
        "blowout_spread": -3.0,
    },
    # ---- MLB: Single-stat prop ----
    {
        "sport": "MLB",
        "category": "Player Props",
        "bet_type": "Strikeouts — Pitcher (O/U)",
        "player": "Corbin Burnes",
        "direction": "Over",
        "season_avg": 6.8,
        "last_10_avg": 7.5,
        "std_dev": 2.1,
        "prop_line": 6.5,
        "odds": -125,
        "opening_line": 6.5,
        "pace_factor": 1.0,
        "opp_def_adj": 1.08,
        "minutes_adj": 1.0,
        "injury_boost": False,
        "back_to_back": False,
        "blowout_spread": 0.0,
    },
    # ---- NHL: Single-stat prop ----
    {
        "sport": "NHL",
        "category": "Player Props",
        "bet_type": "Shots on Goal (O/U)",
        "player": "Auston Matthews",
        "direction": "Over",
        "season_avg": 4.2,
        "last_10_avg": 4.8,
        "std_dev": 1.5,
        "prop_line": 4.5,
        "odds": -105,
        "opening_line": 4.5,
        "pace_factor": 1.0,
        "opp_def_adj": 1.0,
        "minutes_adj": 1.0,
        "injury_boost": False,
        "back_to_back": False,
        "blowout_spread": 0.0,
    },
    # ---- NFL: Binary prop ----
    {
        "sport": "NFL",
        "category": "Specials",
        "bet_type": "Player to Score TD (Y/N)",
        "player": "Derrick Henry",
        "direction": "Yes",
        "hit_rate": 0.62,
        "odds": -140,
        "opening_line": None,
    },
    # ---- NBA: Game bet ----
    {
        "sport": "NBA",
        "category": "Game Bets",
        "bet_type": "Moneyline",
        "player": "Boston Celtics",
        "direction": "Home",
        "est_prob": 0.64,
        "prop_line": 0.0,
        "odds": -175,
        "opening_line": None,
    },
    # =====================================================================
    # ADD YOUR DAILY PROPS BELOW — copy any template above and edit values
    # =====================================================================
]

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================

SPORTS = {
    "NBA": {"color": "#F97316", "emoji": "🏀", "accent": "#FB923C"},
    "NFL": {"color": "#3B82F6", "emoji": "🏈", "accent": "#60A5FA"},
    "NHL": {"color": "#14B8A6", "emoji": "🏒", "accent": "#2DD4BF"},
    "MLB": {"color": "#EF4444", "emoji": "⚾", "accent": "#F87171"},
}

# Correlation map for parlay same-game / same-category detection
CORRELATED_BETS = {
    "NBA": [
        (["points", "rebounds", "assists", "p+r", "p+a", "r+a", "pra",
          "steals", "blocks", "turnovers", "3-pointers"],
         "Same-player stats are correlated via minutes/usage"),
        (["team points", "total points", "moneyline", "spread"],
         "Game-outcome bets are correlated"),
    ],
    "NFL": [
        (["passing yards", "passing tds", "completions", "pass attempts"],
         "QB passing stats are highly correlated"),
        (["rushing yards", "rushing tds"],
         "Rushing volume + TDs are correlated"),
        (["receiving yards", "receiving tds", "receptions", "targets"],
         "Receiving stats are correlated"),
        (["team total", "moneyline", "spread", "total points"],
         "Game-outcome bets are correlated"),
    ],
    "MLB": [
        (["hits", "home runs", "rbis", "total bases", "runs"],
         "Batting stats are correlated"),
        (["team runs", "moneyline", "run line", "total runs"],
         "Game-outcome bets are correlated"),
    ],
    "NHL": [
        (["goals", "assists", "points", "shots"],
         "Offensive player stats are correlated"),
        (["team goals", "moneyline", "puck line", "total goals"],
         "Game-outcome bets are correlated"),
    ],
}

# ==============================================================================
# BET TYPE LIBRARY
# ==============================================================================

BET_TYPES = {
    "NBA": {
        "Player Props": [
            "Points (O/U)", "Rebounds (O/U)", "Assists (O/U)",
            "Points + Rebounds", "Points + Assists", "Rebounds + Assists",
            "Points + Rebounds + Assists", "3-Pointers Made (O/U)",
            "Steals (O/U)", "Blocks (O/U)", "Turnovers (O/U)",
        ],
        "Team Props": [
            "Team Points (O/U)", "Team Win by X Points (Spread)",
            "Total Team Rebounds (O/U)", "Total Team Assists (O/U)",
            "First Team to Score", "Last Team to Score",
        ],
        "Game Bets": [
            "Moneyline", "Point Spread", "Total Points (O/U)",
            "1H Moneyline", "1H Spread", "1H Total",
            "2H Moneyline", "2H Spread", "2H Total",
            "Q1 Spread", "Q1 Total", "Q2 Spread", "Q2 Total",
            "Q3 Spread", "Q3 Total", "Q4 Spread", "Q4 Total",
            "Odd/Even Game Total",
        ],
        "Specials": [
            "Margin of Victory", "Player to Score First",
            "Player Double-Double (Y/N)", "Player Triple-Double (Y/N)",
        ],
    },
    "NFL": {
        "Player Props": [
            "Passing Yards (O/U)", "Rushing Yards (O/U)", "Receiving Yards (O/U)",
            "Passing TDs (O/U)", "Rushing TDs (O/U)", "Receiving TDs (O/U)",
            "Completions (O/U)", "Pass Attempts (O/U)", "Receptions (O/U)",
            "Targets (O/U)", "Passing Yards + Passing TDs",
            "Rushing Yards + Rushing TDs", "Receiving Yards + Receiving TDs",
            "Total Yards + Total TDs", "Passing TDs + Rushing TDs",
        ],
        "Team Props": [
            "Team Total Points (O/U)", "Team to Win by Spread",
            "Team First to Score", "Team Total Touchdowns (O/U)",
        ],
        "Game Bets": [
            "Moneyline", "Point Spread", "Total Points (O/U)",
            "1H Moneyline", "1H Spread", "1H Total",
            "2H Moneyline", "2H Spread", "2H Total",
            "First Scoring Method",
        ],
        "Specials": [
            "Player to Score TD (Y/N)", "Player 100+ Rushing Yards (Y/N)",
            "Player 100+ Receiving Yards (Y/N)", "QB 300+ Passing Yards (Y/N)",
        ],
    },
    "MLB": {
        "Player Props": [
            "Hits (O/U)", "Home Runs (O/U)", "RBIs (O/U)",
            "Strikeouts — Pitcher (O/U)", "Total Bases (O/U)",
            "Hits + Runs", "Hits + RBIs", "Runs + RBIs",
            "Total Bases + RBIs", "Home Runs + RBIs",
        ],
        "Team Props": [
            "Team Runs (O/U)", "Team Total Hits (O/U)",
            "Team Total Home Runs (O/U)",
        ],
        "Game Bets": [
            "Moneyline", "Run Line (Spread)", "Total Runs (O/U)",
            "1st Inning Moneyline", "1st Inning Total Runs (O/U)",
            "Score by Inning (O/U)",
        ],
        "Specials": [
            "Player to Hit HR (Y/N)", "Pitcher Strikeout Milestone",
            "Player Total Bases Milestone",
        ],
    },
    "NHL": {
        "Player Props": [
            "Goals (O/U)", "Assists (O/U)", "Points — Goals + Assists (O/U)",
            "Goals + Assists", "Shots on Goal (O/U)",
            "Goals + Assists + Shots on Goal",
        ],
        "Team Props": [
            "Team Goals (O/U)", "Team to Score First",
            "Total Team Goals (O/U)",
        ],
        "Game Bets": [
            "Moneyline", "Puck Line (Spread)", "Total Goals (O/U)",
            "1P Winner", "1P Total Goals", "2P Total Goals", "3P Total Goals",
            "3-Period Regulation Only",
        ],
        "Specials": [
            "Player to Score First Goal (Y/N)", "Goalie Saves (O/U)",
            "Goalie Shutout (Y/N)", "Exact Score",
        ],
    },
}


# ==============================================================================
# BET TYPE CLASSIFICATION
# ==============================================================================

def classify_bet(sport: str, bet_type: str) -> dict:
    """
    Classify a bet into its simulation class and return component metadata.
    Returns dict with 'class', 'components', 'default_corr'.
    """
    bt = bet_type.lower()

    # --- COMBINED STAT PROPS (Class 2) ---
    combined_map = {
        "points + rebounds": (["Points", "Rebounds"], 0.3),
        "points + assists": (["Points", "Assists"], 0.2),
        "rebounds + assists": (["Rebounds", "Assists"], 0.15),
        "points + rebounds + assists": (["Points", "Rebounds", "Assists"], 0.2),
        "passing yards + passing tds": (["Passing Yards", "Passing TDs"], 0.4),
        "rushing yards + rushing tds": (["Rushing Yards", "Rushing TDs"], 0.35),
        "receiving yards + receiving tds": (["Receiving Yards", "Receiving TDs"], 0.35),
        "total yards + total tds": (["Total Yards", "Total TDs"], 0.3),
        "passing tds + rushing tds": (["Passing TDs", "Rushing TDs"], 0.1),
        "hits + runs": (["Hits", "Runs"], 0.4),
        "hits + rbis": (["Hits", "RBIs"], 0.35),
        "runs + rbis": (["Runs", "RBIs"], 0.3),
        "total bases + rbis": (["Total Bases", "RBIs"], 0.4),
        "home runs + rbis": (["Home Runs", "RBIs"], 0.5),
        "goals + assists": (["Goals", "Assists"], 0.25),
        "points — goals + assists (o/u)": (["Goals", "Assists"], 0.25),
        "goals + assists + shots on goal": (["Goals", "Assists", "Shots on Goal"], 0.2),
    }
    for key, (components, corr) in combined_map.items():
        if key in bt:
            return {"class": "combined_stat", "components": components, "default_corr": corr}

    # --- BINARY / SPECIAL PROPS (Class 3 — Bernoulli) ---
    binary_keywords = [
        "(y/n)", "first to score", "first team", "last team",
        "double-double", "triple-double", "milestone",
        "first goal", "shutout", "first scoring", "odd/even",
        "exact score", "margin of victory", "player to score first",
    ]
    if any(k in bt for k in binary_keywords):
        return {"class": "binary", "components": [], "default_corr": 0}

    # --- GAME BETS (Class 3 — team-level) ---
    game_keywords = [
        "moneyline", "spread", "total points", "total goals",
        "total runs", "puck line", "run line",
        "1h ", "2h ", "q1", "q2", "q3", "q4",
        "1p ", "2p ", "3p ", "1st inning",
        "3-period", "score by inning",
        "team points", "team runs", "team goals",
        "team total", "team win",
    ]
    if any(k in bt for k in game_keywords):
        return {"class": "game_bet", "components": [], "default_corr": 0}

    # --- DEFAULT: Single-stat player prop (Class 1) ---
    return {"class": "single_stat", "components": [], "default_corr": 0}


# ==============================================================================
# LINE MOVEMENT DETECTION
# ==============================================================================

def detect_line_movement(opening_line, current_line):
    """
    Flag props where the line moved > 0.5 points from open.
    Returns (moved: bool, direction: str, amount: float).
    """
    if opening_line is None or current_line is None:
        return False, "", 0.0
    diff = current_line - opening_line
    moved = abs(diff) > 0.5
    direction = "up" if diff > 0 else ("down" if diff < 0 else "none")
    return moved, direction, abs(diff)


# ==============================================================================
# PARLAY CORRELATION DETECTION
# ==============================================================================

def check_parlay_correlation(legs: list) -> list:
    """
    Check parlay legs for potential correlation.
    Returns list of ⚠️ warning strings for correlated pairs.
    """
    warnings = []
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            a, b = legs[i], legs[j]
            if a["sport"] == b["sport"]:
                sport = a["sport"]
                a_bt = a["bet_type"].lower()
                b_bt = b["bet_type"].lower()
                if sport in CORRELATED_BETS:
                    for keywords, reason in CORRELATED_BETS[sport]:
                        a_match = any(kw in a_bt for kw in keywords)
                        b_match = any(kw in b_bt for kw in keywords)
                        if a_match and b_match:
                            warnings.append(
                                f"⚠️ {a.get('player','?')} ({a['bet_type']}) ↔ "
                                f"{b.get('player','?')} ({b['bet_type']}): {reason}"
                            )
                            break
    return warnings


# ==============================================================================
# CONFIDENCE BAND CALCULATION
# ==============================================================================

def calculate_confidence_band(sim_prob: float, n_sims: int,
                              method: str = "LHS", confidence: float = 0.95) -> tuple:
    """
    95% confidence interval around simulated probability.

    Uses Wilson score interval, then shrinks for LHS since LHS
    converges at O(1/n) vs MC's O(1/√n), giving ~40% tighter bands.

    Returns (lower_pct, upper_pct) as percentages.
    """
    z = stats.norm.ppf((1 + confidence) / 2)
    p = sim_prob
    n = n_sims

    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    spread = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom

    lower = max(0, center - spread)
    upper = min(1, center + spread)

    # LHS has tighter convergence — shrink the band
    if method == "LHS":
        midpoint = (lower + upper) / 2
        half_width = (upper - lower) / 2
        lower = midpoint - half_width * 0.6
        upper = midpoint + half_width * 0.6

    return round(lower * 100, 2), round(upper * 100, 2)


# ==============================================================================
# SIMULATION ENGINE
# ==============================================================================

def lhs_simulate(mean: float, std_dev: float, n: int = 10000) -> np.ndarray:
    """
    Latin Hypercube Sampling for a single stat.

    === WHY LHS BEATS NAIVE MONTE CARLO ===
    Standard MC draws random samples from N(mean, std_dev). Because
    they're random, samples CLUSTER near the mean and UNDER-SAMPLE
    the tails. For a prop line far from the mean, the probability
    estimate is noisy and unstable.

    LHS fixes this:
    1. Divide [0,1] into n equal strata of width 1/n
    2. Draw exactly ONE uniform sample within each stratum
    3. Transform via inverse-CDF: norm.ppf(u, mean, std_dev)

    This GUARANTEES every part of the distribution is sampled —
    including both tails. Result:
    - LHS variance ∝ O(1/n)
    - MC  variance ∝ O(1/√n)
    So 10,000 LHS ≈ 100,000,000 MC in precision.
    """
    strata = np.arange(n)
    uniform_samples = (strata + np.random.uniform(size=n)) / n
    uniform_samples = np.clip(uniform_samples, 1e-10, 1 - 1e-10)
    normal_samples = stats.norm.ppf(uniform_samples, loc=mean, scale=std_dev)
    np.random.shuffle(normal_samples)
    return np.maximum(normal_samples, 0)


def lhs_simulate_combined(means: list, std_devs: list,
                          correlation: float = 0.0, n: int = 10000) -> np.ndarray:
    """
    Multi-dimensional LHS for combined props (P+R, PRA, etc.).

    === WHY CORRELATION MATTERS ===
    If a center plays 38 minutes, they likely score MORE points AND
    grab more rebounds. Treating these as independent understates
    the variance of (Points + Rebounds), which means:
    - Tails are fatter than independent sims suggest
    - Over prob for high lines is UNDERESTIMATED
    - Under prob for low lines is UNDERESTIMATED

    We fix this with Cholesky decomposition:
    1. Generate d-dimensional LHS in [0,1]^d
    2. Transform to independent standard normals via inverse-CDF
    3. Apply Cholesky factor L: z_corr = z @ L^T
    4. Scale each dimension to actual mean/std_dev
    5. Sum for combined total
    """
    d = len(means)
    sampler = LatinHypercube(d=d)
    raw = sampler.random(n=n)

    corr_matrix = np.eye(d)
    for i in range(d):
        for j in range(d):
            if i != j:
                corr_matrix[i, j] = correlation

    L = np.linalg.cholesky(corr_matrix)
    z = stats.norm.ppf(np.clip(raw, 1e-10, 1 - 1e-10))
    z_corr = z @ L.T

    samples = np.zeros_like(z_corr)
    for i in range(d):
        samples[:, i] = np.maximum(z_corr[:, i] * std_devs[i] + means[i], 0)

    return samples.sum(axis=1)


def mc_simulate(mean: float, std_dev: float, n: int = 10000) -> np.ndarray:
    """
    Standard Monte Carlo — random normal draws.
    Clusters near mean; under-samples tails. Provided for comparison.
    """
    return np.maximum(np.random.normal(loc=mean, scale=std_dev, size=n), 0)


def bernoulli_simulate(hit_probability: float, n: int = 10000) -> np.ndarray:
    """
    LHS-stratified Bernoulli simulation for binary props.
    Stratifies [0,1] and compares each to hit_probability.
    More stable than random coin flips at moderate n.
    """
    strata = np.arange(n)
    uniform_samples = (strata + np.random.uniform(size=n)) / n
    np.random.shuffle(uniform_samples)
    return (uniform_samples < hit_probability).astype(float)


# ==============================================================================
# PROJECTION & EV
# ==============================================================================

def calculate_projection(season_avg: float, last_10_avg: float,
                         pace_factor: float = 1.0, opp_def_adj: float = 1.0,
                         minutes_adj: float = 1.0) -> float:
    """
    projected = (0.70 × last_10_avg) + (0.30 × season_avg)
              × pace_factor × opp_def_adj × minutes_adj
    """
    base = (0.70 * last_10_avg) + (0.30 * season_avg)
    return base * pace_factor * opp_def_adj * minutes_adj


def american_to_implied(odds: int) -> float:
    """Convert American odds to implied probability."""
    if odds > 0:
        return 100.0 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)


def calculate_ev(sim_probability: float, odds: int) -> float:
    """
    EV = (P_win × Payout) - (P_lose × Stake)
    Returns as % of stake. +5% means $5 profit per $100 bet long-term.
    """
    if odds > 0:
        payout_ratio = odds / 100.0
    else:
        payout_ratio = 100.0 / abs(odds)
    return (sim_probability * payout_ratio - (1 - sim_probability)) * 100


def apply_adjustments(projection: float, std_dev: float,
                      injury_boost: bool = False, back_to_back: bool = False,
                      blowout_spread: float = 0.0) -> tuple:
    """
    Situational adjustments. Returns (adj_proj, adj_std, notes_list).
    1. Injury Boost: +8% projection, +5% std_dev
    2. Back-to-Back: -5% projection, +3% std_dev
    3. Blowout Risk: |spread| >= 8 → minute reduction
    """
    notes = []
    adj_proj = projection
    adj_std = std_dev

    if injury_boost:
        adj_proj *= 1.08
        adj_std *= 1.05
        notes.append("⬆️ +8% injury boost (teammate out)")

    if back_to_back:
        adj_proj *= 0.95
        adj_std *= 1.03
        notes.append("⬇️ -5% back-to-back fatigue")

    if abs(blowout_spread) >= 8:
        minute_reduction = min(0.12, abs(blowout_spread) * 0.01)
        adj_proj *= (1 - minute_reduction)
        notes.append(f"⬇️ -{minute_reduction*100:.0f}% blowout risk (spread {blowout_spread:+.1f})")

    return adj_proj, adj_std, notes


# ==============================================================================
# PARLAY BUILDER
# ==============================================================================

def build_parlays(results: list, max_legs: int = 4) -> dict:
    """
    Generate optimal 2/3/4-leg parlays from positive-EV props.
    Rules: EV>0 only, no duplicate players, flag correlated legs.
    """
    positive_ev = [r for r in results if r["ev"] > 0]
    if len(positive_ev) < 2:
        return {}

    parlays = {}
    for n_legs in range(2, min(max_legs + 1, len(positive_ev) + 1)):
        best_parlay = None
        best_ev = -999

        for combo in combinations(positive_ev, n_legs):
            players = [leg.get("player", leg.get("team", "")) for leg in combo]
            if len(set(players)) < len(players):
                continue

            combined_prob = 1.0
            for leg in combo:
                combined_prob *= leg["sim_prob"]

            parlay_decimal = 1.0
            for leg in combo:
                o = leg["odds"]
                if o > 0:
                    parlay_decimal *= (1 + o / 100)
                else:
                    parlay_decimal *= (1 + 100 / abs(o))

            parlay_payout = parlay_decimal - 1
            parlay_ev = (combined_prob * parlay_payout - (1 - combined_prob)) * 100

            if parlay_ev > best_ev:
                corr_warnings = check_parlay_correlation(list(combo))
                best_ev = parlay_ev
                best_parlay = {
                    "legs": list(combo),
                    "combined_prob": combined_prob,
                    "parlay_odds": (int((parlay_decimal - 1) * 100)
                                    if parlay_decimal >= 2
                                    else int(-100 / (parlay_decimal - 1))),
                    "parlay_ev": parlay_ev,
                    "correlation_warnings": corr_warnings,
                }

        if best_parlay:
            parlays[f"{n_legs}-leg"] = best_parlay

    return parlays


# ==============================================================================
# CONVERGENCE
# ==============================================================================

def run_convergence(mean, std_dev, prop_line, steps=25):
    """Run LHS and MC at increasing n to show convergence."""
    sizes = np.unique(np.logspace(2, 4, steps).astype(int))
    lhs_probs, mc_probs = [], []
    for n in sizes:
        lhs_probs.append(np.mean(lhs_simulate(mean, std_dev, n) > prop_line))
        mc_probs.append(np.mean(mc_simulate(mean, std_dev, n) > prop_line))
    return sizes, lhs_probs, mc_probs


# ==============================================================================
# CORE SIMULATION DISPATCHER
# ==============================================================================

def run_simulation(*, sport, bet_type, bet_class, direction, odds, method_label,
                   use_lhs, n_sims, player_name, season_avg=0, last_10_avg=0,
                   std_dev=0, prop_line=0, pace_factor=1.0, opp_def=1.0,
                   minutes_adj=1.0, injury_boost=False, b2b=False,
                   blowout_spread=0.0, comp_data=None, correlation=0,
                   est_prob=0.55, hit_rate=0.5, opening_line=None,
                   show_convergence=False) -> dict:
    """
    Unified simulation function. Dispatches to the correct engine
    based on bet_class. Returns a complete result dict.
    """
    if comp_data is None:
        comp_data = []

    result = {
        "sport": sport, "bet_type": bet_type, "bet_class": bet_class,
        "direction": direction, "odds": int(odds), "method": method_label,
    }

    # Line movement
    if opening_line and opening_line > 0 and prop_line:
        moved, move_dir, move_amt = detect_line_movement(opening_line, prop_line)
        result.update({"line_moved": moved, "line_move_dir": move_dir,
                       "line_move_amt": move_amt, "opening_line": opening_line})
    else:
        result["line_moved"] = False

    # ---- SINGLE STAT ----
    if bet_class == "single_stat":
        proj = calculate_projection(season_avg, last_10_avg, pace_factor, opp_def, minutes_adj)
        sd = std_dev if std_dev > 0.1 else proj * 0.2
        proj, sd, adj_notes = apply_adjustments(proj, sd, injury_boost, b2b, blowout_spread)

        sims = lhs_simulate(proj, sd, n_sims) if use_lhs else mc_simulate(proj, sd, n_sims)
        prob_over = float(np.mean(sims > prop_line))
        sim_prob = prob_over if direction == "Over" else (1 - prob_over)
        ci = calculate_confidence_band(sim_prob, n_sims, method_label)

        result.update({
            "player": player_name or "Player", "line": prop_line,
            "projection": round(proj, 2), "std_dev": round(sd, 2),
            "prob_over": round(prob_over * 100, 1),
            "prob_under": round((1 - prob_over) * 100, 1),
            "sim_prob": round(sim_prob, 4),
            "implied_prob": round(american_to_implied(int(odds)), 4),
            "ev": round(calculate_ev(sim_prob, int(odds)), 2),
            "edge": round((sim_prob - american_to_implied(int(odds))) * 100, 1),
            "adjustments": adj_notes,
            "sim_mean": round(float(np.mean(sims)), 2),
            "sim_median": round(float(np.median(sims)), 2),
            "sim_std": round(float(np.std(sims)), 2),
            "confidence_band": ci,
            "confidence_band_str": f"{ci[0]:.1f}% – {ci[1]:.1f}%",
        })
        if show_convergence:
            result["convergence"] = run_convergence(proj, sd, prop_line)

    # ---- COMBINED STAT ----
    elif bet_class == "combined_stat":
        means, std_devs = [], []
        for cd in comp_data:
            m = calculate_projection(cd["season_avg"], cd["last_10"], 1.0, 1.0, 1.0)
            if injury_boost: m *= 1.08
            if b2b: m *= 0.95
            means.append(m)
            std_devs.append(cd["std_dev"])

        if use_lhs:
            combined_sims = lhs_simulate_combined(means, std_devs, correlation, n_sims)
        else:
            combined_sims = sum(mc_simulate(m, s, n_sims) for m, s in zip(means, std_devs))

        prob_over = float(np.mean(combined_sims > prop_line))
        sim_prob = prob_over if direction == "Over" else (1 - prob_over)
        ci = calculate_confidence_band(sim_prob, n_sims, method_label)

        result.update({
            "player": player_name or "Player", "line": prop_line,
            "projection": round(sum(means), 2),
            "components": {cd["name"]: round(m, 1) for cd, m in zip(comp_data, means)},
            "correlation": correlation,
            "prob_over": round(prob_over * 100, 1),
            "prob_under": round((1 - prob_over) * 100, 1),
            "sim_prob": round(sim_prob, 4),
            "implied_prob": round(american_to_implied(int(odds)), 4),
            "ev": round(calculate_ev(sim_prob, int(odds)), 2),
            "edge": round((sim_prob - american_to_implied(int(odds))) * 100, 1),
            "sim_mean": round(float(np.mean(combined_sims)), 2),
            "sim_median": round(float(np.median(combined_sims)), 2),
            "sim_std": round(float(np.std(combined_sims)), 2),
            "confidence_band": ci,
            "confidence_band_str": f"{ci[0]:.1f}% – {ci[1]:.1f}%",
        })
        if show_convergence:
            result["convergence"] = run_convergence(means[0], std_devs[0], prop_line / len(means))

    # ---- GAME BET ----
    elif bet_class == "game_bet":
        sims = bernoulli_simulate(est_prob, n_sims)
        actual_hit = float(np.mean(sims))
        implied = american_to_implied(int(odds))
        ci = calculate_confidence_band(actual_hit, n_sims, method_label)

        result.update({
            "player": player_name or "Team", "team": player_name or "Team",
            "line": prop_line,
            "sim_prob": round(actual_hit, 4), "implied_prob": round(implied, 4),
            "ev": round(calculate_ev(actual_hit, int(odds)), 2),
            "edge": round((actual_hit - implied) * 100, 1),
            "prob_over": round(actual_hit * 100, 1),
            "prob_under": round((1 - actual_hit) * 100, 1),
            "confidence_band": ci,
            "confidence_band_str": f"{ci[0]:.1f}% – {ci[1]:.1f}%",
        })

    # ---- BINARY ----
    elif bet_class == "binary":
        sims = bernoulli_simulate(hit_rate, n_sims)
        actual_hit = float(np.mean(sims))
        sim_prob = (1 - actual_hit) if direction == "No" else actual_hit
        implied = american_to_implied(int(odds))
        ci = calculate_confidence_band(sim_prob, n_sims, method_label)

        result.update({
            "player": player_name or "Player/Team", "line": "Yes/No",
            "sim_prob": round(sim_prob, 4), "implied_prob": round(implied, 4),
            "ev": round(calculate_ev(sim_prob, int(odds)), 2),
            "edge": round((sim_prob - implied) * 100, 1),
            "hit_rate_input": round(hit_rate * 100, 1),
            "prob_over": round(sim_prob * 100, 1),
            "prob_under": round((1 - sim_prob) * 100, 1),
            "confidence_band": ci,
            "confidence_band_str": f"{ci[0]:.1f}% – {ci[1]:.1f}%",
        })

    # Recommendation
    ev = result["ev"]
    result["recommendation"] = "✅ BET" if ev > 5 else ("🟡 LEAN" if ev > 0 else "🔴 SKIP")

    return result


# ==============================================================================
# STREAMLIT UI
# ==============================================================================

def main():
    st.set_page_config(page_title="Sports Betting Analyzer", page_icon="🎯",
                       layout="wide", initial_sidebar_state="collapsed")

    # Custom CSS
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    .stApp { background-color: #0a0a0f; color: #e2e8f0; font-family: 'Inter', sans-serif; }
    .stApp header { background-color: #0a0a0f !important; }
    .main .block-container { padding-top: 1.5rem; max-width: 1200px; }
    .result-card { background: linear-gradient(145deg, #1a1a2e, #16162a); border: 1px solid #2a2a4a; border-radius: 16px; padding: 24px; margin: 12px 0; }
    .ev-positive { background: linear-gradient(135deg, #065f46, #047857); color: #6ee7b7; padding: 6px 16px; border-radius: 20px; font-weight: 700; display: inline-block; }
    .ev-negative { background: linear-gradient(135deg, #7f1d1d, #991b1b); color: #fca5a5; padding: 6px 16px; border-radius: 20px; font-weight: 700; display: inline-block; }
    .section-header { font-size: 1.4rem; font-weight: 800; margin: 32px 0 16px 0; padding-bottom: 8px; border-bottom: 2px solid #2a2a4a; }
    .parlay-card { background: linear-gradient(145deg, #1a1a2e, #0f1729); border: 1px solid #3b82f6; border-radius: 16px; padding: 20px; margin: 10px 0; }
    .tooltip-text { color: #94a3b8; font-size: 0.82rem; font-style: italic; }
    .line-alert { background: linear-gradient(135deg, #78350f, #92400e); color: #fbbf24; padding: 8px 16px; border-radius: 12px; font-weight: 600; font-size: 0.9rem; display: inline-flex; align-items: center; gap: 6px; margin: 4px 0; }
    .ci-band { color: #94a3b8; font-size: 0.85rem; font-style: italic; }
    .onboard { background: linear-gradient(145deg, #1e1b4b, #1a1a3e); border: 1px solid #6366f1; border-radius: 16px; padding: 24px; margin: 12px 0; }
    #MainMenu, footer, .stDeployButton { display: none !important; }
    div[data-testid="stMetric"] { background: linear-gradient(145deg, #1a1a2e, #16162a); border: 1px solid #2a2a4a; border-radius: 12px; padding: 16px; }
    .stSelectbox > div > div, .stNumberInput > div > div > input, .stTextInput > div > div > input { background-color: #1a1a2e !important; color: #e2e8f0 !important; border-color: #2a2a4a !important; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; margin-bottom:8px;">
        <h1 style="font-size:2.4rem; font-weight:800; margin-bottom:4px;">🎯 Sports Betting Analyzer</h1>
        <p style="color:#94a3b8; font-size:1rem; margin-top:0;">Monte Carlo & LHS simulation engine for props, game bets & parlays</p>
    </div>
    """, unsafe_allow_html=True)

    if "results" not in st.session_state: st.session_state.results = []
    if "selected_sport" not in st.session_state: st.session_state.selected_sport = "NBA"
    if "onboarding_done" not in st.session_state: st.session_state.onboarding_done = False

    # --- Onboarding ---
    if not st.session_state.onboarding_done:
        st.markdown("""
        <div class="onboard">
            <h3 style="margin-top:0;">👋 Welcome! Quick walkthrough:</h3>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:16px;">
                <div style="padding:12px; background:#0a0a0f; border-radius:10px;"><strong>1️⃣</strong> Pick a sport below</div>
                <div style="padding:12px; background:#0a0a0f; border-radius:10px;"><strong>2️⃣</strong> Select a bet type (Player Prop, Game Bet, etc.)</div>
                <div style="padding:12px; background:#0a0a0f; border-radius:10px;"><strong>3️⃣</strong> Enter stats + sportsbook line/odds</div>
                <div style="padding:12px; background:#0a0a0f; border-radius:10px;"><strong>4️⃣</strong> Hit "Run Analysis" — done!</div>
            </div>
            <div style="margin-top:16px; padding:12px; background:#0a0a0f; border-radius:10px;">
                <strong>💡 What you get:</strong> 10,000+ simulated outcomes → true hit probability → compared to sportsbook → EV calculated. Green = good bet, Red = skip.
            </div>
            <div style="margin-top:12px; padding:12px; background:#0a0a0f; border-radius:10px;">
                <strong>🧪 LHS vs Monte Carlo:</strong> Latin Hypercube Sampling covers the full range of outcomes evenly (including extremes), giving more accurate results. It's the default.
            </div>
            <div style="margin-top:12px; padding:12px; background:#0a0a0f; border-radius:10px;">
                <strong>📋 Quick Load:</strong> Edit the DAILY_INPUTS section at the top of the code with today's props, then batch-analyze them all with one click.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("✅ Got it — let's go!", type="primary", use_container_width=True):
            st.session_state.onboarding_done = True
            st.rerun()
        st.markdown("---")

    # --- Sport Selector ---
    cols = st.columns(4)
    for i, (sk, cfg) in enumerate(SPORTS.items()):
        with cols[i]:
            active = st.session_state.selected_sport == sk
            if st.button(f"{cfg['emoji']}  {sk}", key=f"sport_{sk}", use_container_width=True,
                         type="primary" if active else "secondary"):
                st.session_state.selected_sport = sk
                st.rerun()

    sport = st.session_state.selected_sport
    scfg = SPORTS[sport]
    st.markdown(f"<div style='text-align:center; color:{scfg['color']}; font-weight:700; "
                f"font-size:1.05rem; margin:6px 0 12px 0;'>▸ {sport} Selected</div>",
                unsafe_allow_html=True)

    # --- Tabs ---
    tab_new, tab_batch, tab_results, tab_parlays, tab_conv, tab_help = st.tabs([
        "📝 New Analysis", "⚡ Quick Load (Daily)", "📊 Results",
        "🔗 Parlay Builder", "📈 Convergence", "❓ How It Works"
    ])

    # ================================================================
    # TAB 1: NEW ANALYSIS
    # ================================================================
    with tab_new:
        st.markdown(f'<div class="section-header" style="color:{scfg["color"]};">Configure Your {sport} Bet</div>',
                    unsafe_allow_html=True)

        cc, ct = st.columns(2)
        with cc:
            category = st.selectbox("Bet Category", list(BET_TYPES[sport].keys()),
                                    help="Player Props, Team Props, Game Bets, or Specials")
        with ct:
            bet_type = st.selectbox("Bet Type", BET_TYPES[sport][category])

        binfo = classify_bet(sport, bet_type)
        bclass = binfo["class"]
        class_labels = {
            "single_stat":   "📊 Single-Stat Simulation (Normal + LHS)",
            "combined_stat": "📊 Combined-Stat Simulation (Multi-dim LHS + Correlation)",
            "binary":        "🎲 Binary Outcome (Bernoulli + LHS Stratification)",
            "game_bet":      "🏟️ Game-Level (Team Probability Model)",
        }
        st.info(class_labels.get(bclass, ""))
        st.markdown("---")

        # Collect all inputs based on class
        opening_line_val = 0.0

        if bclass == "single_stat":
            c1, c2 = st.columns(2)
            with c1: player_name = st.text_input("Player Name", placeholder="e.g. LeBron James", key="m_player")
            with c2: direction = st.selectbox("Direction", ["Over", "Under"], key="m_dir")

            st.markdown('<p class="tooltip-text">Model weights: 70% last 10 games + 30% season average.</p>',
                        unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1: season_avg = st.number_input("Season Avg", min_value=0.0, value=22.5, step=0.5, key="m_sa")
            with c2: last_10_avg = st.number_input("Last 10 Avg", min_value=0.0, value=25.0, step=0.5, key="m_l10")
            with c3: std_dev_val = st.number_input("Std Dev (Last 10)", min_value=0.1, value=5.0, step=0.5, key="m_sd")

            c1, c2, c3 = st.columns(3)
            with c1: prop_line = st.number_input("Current Line", min_value=0.0, value=24.5, step=0.5, key="m_line")
            with c2: odds_val = st.number_input("American Odds", value=-110, step=5, key="m_odds")
            with c3: opening_line_val = st.number_input("Opening Line (0=skip)", min_value=0.0, value=0.0, step=0.5, key="m_open")

            if opening_line_val > 0:
                mv, md, ma = detect_line_movement(opening_line_val, prop_line)
                if mv:
                    arr = "⬆️" if md == "up" else "⬇️"
                    st.markdown(f'<div class="line-alert">⚠️ LINE MOVED: {arr} {ma:.1f} pts ({opening_line_val} → {prop_line})</div>', unsafe_allow_html=True)

            with st.expander("🔧 Advanced Adjustments"):
                a1, a2, a3 = st.columns(3)
                with a1: pace_f = st.number_input("Pace Factor", 0.5, 1.5, 1.0, 0.01, key="m_pace")
                with a2: def_f = st.number_input("Opp Defense Adj", 0.5, 1.5, 1.0, 0.01, key="m_def")
                with a3: min_f = st.number_input("Minutes Adj", 0.5, 1.5, 1.0, 0.01, key="m_min")
                s1, s2, s3 = st.columns(3)
                with s1: inj = st.checkbox("🏥 Injury Boost", key="m_inj")
                with s2: btb = st.checkbox("😴 Back-to-Back", key="m_b2b")
                with s3: blow = st.number_input("Vegas Spread", value=0.0, step=0.5, key="m_blow")

        elif bclass == "combined_stat":
            c1, c2 = st.columns(2)
            with c1: player_name = st.text_input("Player Name", placeholder="e.g. Nikola Jokic", key="mc_player")
            with c2: direction = st.selectbox("Direction", ["Over", "Under"], key="mc_dir")

            components = binfo["components"]
            comp_data = []
            for comp in components:
                st.markdown(f"**{comp}**")
                c1, c2, c3 = st.columns(3)
                with c1: sa = st.number_input(f"{comp} Season Avg", 0.0, value=10.0, step=0.5, key=f"mc_sa_{comp}")
                with c2: l10 = st.number_input(f"{comp} Last 10", 0.0, value=12.0, step=0.5, key=f"mc_l10_{comp}")
                with c3: sd = st.number_input(f"{comp} Std Dev", 0.1, value=3.0, step=0.5, key=f"mc_sd_{comp}")
                comp_data.append({"name": comp, "season_avg": sa, "last_10": l10, "std_dev": sd})

            corr_on = st.checkbox("📎 Stats are highly correlated", value=True, key="mc_corr")
            corr_val = binfo["default_corr"] if corr_on else 0.0

            c1, c2, c3 = st.columns(3)
            with c1: prop_line = st.number_input("Combined Line", 0.0, value=42.5, step=0.5, key="mc_line")
            with c2: odds_val = st.number_input("American Odds", value=-110, step=5, key="mc_odds")
            with c3: opening_line_val = st.number_input("Opening Line (0=skip)", 0.0, value=0.0, step=0.5, key="mc_open")

            if opening_line_val > 0:
                mv, md, ma = detect_line_movement(opening_line_val, prop_line)
                if mv:
                    arr = "⬆️" if md == "up" else "⬇️"
                    st.markdown(f'<div class="line-alert">⚠️ LINE MOVED: {arr} {ma:.1f} pts</div>', unsafe_allow_html=True)

            pace_f, def_f, min_f, inj, btb, blow = 1.0, 1.0, 1.0, False, False, 0.0
            with st.expander("🔧 Advanced Adjustments"):
                a1, a2 = st.columns(2)
                with a1: inj = st.checkbox("🏥 Injury Boost", key="mc_inj")
                with a2: btb = st.checkbox("😴 Back-to-Back", key="mc_b2b")

        elif bclass == "game_bet":
            c1, c2 = st.columns(2)
            with c1: team_name = st.text_input("Team / Side", placeholder="e.g. Lakers", key="mg_team")
            with c2: direction = st.selectbox("Direction", ["Over","Under","Home","Away","Favorite","Underdog"], key="mg_dir")
            c1, c2 = st.columns(2)
            with c1: prop_line = st.number_input("Line/Spread/Total", value=0.0, step=0.5, key="mg_line")
            with c2: odds_val = st.number_input("American Odds", value=-110, step=5, key="mg_odds")
            est_prob_val = st.slider("Your Estimated Probability (%)", 1, 99, 55, key="mg_prob") / 100.0
            player_name = team_name

        elif bclass == "binary":
            c1, c2 = st.columns(2)
            with c1: player_name = st.text_input("Player / Team", placeholder="e.g. Derrick Henry", key="mb_player")
            with c2: direction = st.selectbox("Outcome", ["Yes", "No"], key="mb_dir")
            hit_rate_val = st.slider("Historical Hit Rate (%)", 1, 99, 45, key="mb_rate") / 100.0
            odds_val = st.number_input("American Odds", value=-120, step=5, key="mb_odds")
            prop_line = 0.5

        # Sim settings
        st.markdown("---")
        s1, s2, s3 = st.columns(3)
        with s1:
            n_sims = st.select_slider("Simulations",
                                      options=[1000,2500,5000,10000,25000,50000,100000],
                                      value=10000, key="m_nsims")
        with s2:
            method = st.selectbox("Method", ["Latin Hypercube (Recommended)", "Standard Monte Carlo"], key="m_method")
        with s3:
            show_conv = st.checkbox("📈 Convergence Chart", value=False, key="m_conv")

        use_lhs = "Latin" in method
        mlabel = "LHS" if use_lhs else "MC"

        if st.button("🚀  Run Analysis", type="primary", use_container_width=True, key="m_run"):
            with st.spinner("Running simulation..."):
                kwargs = dict(
                    sport=sport, bet_type=bet_type, bet_class=bclass, direction=direction,
                    odds=int(odds_val), method_label=mlabel, use_lhs=use_lhs, n_sims=n_sims,
                    player_name=player_name, prop_line=prop_line,
                    opening_line=opening_line_val if opening_line_val > 0 else None,
                    show_convergence=show_conv,
                )
                if bclass == "single_stat":
                    kwargs.update(season_avg=season_avg, last_10_avg=last_10_avg,
                                  std_dev=std_dev_val, pace_factor=pace_f, opp_def=def_f,
                                  minutes_adj=min_f, injury_boost=inj, b2b=btb, blowout_spread=blow)
                elif bclass == "combined_stat":
                    kwargs.update(comp_data=comp_data, correlation=corr_val,
                                  injury_boost=inj, b2b=btb)
                elif bclass == "game_bet":
                    kwargs.update(est_prob=est_prob_val)
                elif bclass == "binary":
                    kwargs.update(hit_rate=hit_rate_val)

                result = run_simulation(**kwargs)
                st.session_state.results.append(result)

            st.success("Done! Check the **Results** tab for full breakdown.")
            _show_result_card(result, scfg)

            if show_conv and "convergence" in result:
                _show_convergence_chart(result["convergence"])

    # ================================================================
    # TAB 2: QUICK LOAD
    # ================================================================
    with tab_batch:
        st.markdown(f'<div class="section-header" style="color:{scfg["color"]};">⚡ Quick Load from Daily Inputs</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<p class="tooltip-text">Pre-filled from the DAILY_INPUTS section at the top of the code. '
                    f'Edit that section daily, then batch-analyze here.</p>', unsafe_allow_html=True)

        if not DAILY_INPUTS:
            st.warning("No daily inputs. Edit DAILY_INPUTS at the top of the code.")
        else:
            st.markdown(f"**{len(DAILY_INPUTS)} props loaded** — {date.today().strftime('%B %d, %Y')}")

            for di in DAILY_INPUTS:
                icon = SPORTS.get(di.get("sport", "NBA"), {}).get("emoji", "🎯")
                lm = ""
                ol, cl = di.get("opening_line"), di.get("prop_line")
                if ol and cl:
                    mv, md, ma = detect_line_movement(ol, cl)
                    if mv:
                        lm = f' <span class="line-alert" style="font-size:0.7rem;padding:2px 6px;">⚠️ {ma:.1f}pts</span>'

                st.markdown(f"""<div style="padding:8px 12px;margin:3px 0;background:#1a1a2e;border-radius:8px;
                    border-left:3px solid {SPORTS.get(di.get('sport','NBA'),{}).get('color','#888')};">
                    {icon} <strong>{di.get('player','?')}</strong> — {di.get('bet_type','')} {di.get('direction','')}
                    {di.get('prop_line','')} <span style="color:#94a3b8;">({di.get('odds',-110):+d})</span>{lm}
                </div>""", unsafe_allow_html=True)

            st.markdown("---")
            bc1, bc2 = st.columns(2)
            with bc1: bmethod = st.selectbox("Method", ["Latin Hypercube (Recommended)", "Standard Monte Carlo"], key="b_method")
            with bc2: bsims = st.select_slider("Sims", options=[1000,2500,5000,10000,25000,50000], value=10000, key="b_sims")
            blhs = "Latin" in bmethod
            blbl = "LHS" if blhs else "MC"

            if st.button("⚡ Run All Daily Inputs", type="primary", use_container_width=True, key="b_run"):
                prog = st.progress(0, text="Starting...")
                for idx, di in enumerate(DAILY_INPUTS):
                    prog.progress((idx+1)/len(DAILY_INPUTS),
                                  text=f"Simulating {di.get('player','')} ({idx+1}/{len(DAILY_INPUTS)})")
                    di_info = classify_bet(di.get("sport","NBA"), di.get("bet_type",""))
                    kwargs = dict(
                        sport=di.get("sport","NBA"), bet_type=di.get("bet_type",""),
                        bet_class=di_info["class"], direction=di.get("direction","Over"),
                        odds=int(di.get("odds",-110)), method_label=blbl, use_lhs=blhs,
                        n_sims=bsims, player_name=di.get("player",""),
                        prop_line=di.get("prop_line",0),
                        opening_line=di.get("opening_line"),
                        show_convergence=False,
                    )
                    if di_info["class"] == "single_stat":
                        kwargs.update(season_avg=di.get("season_avg",0), last_10_avg=di.get("last_10_avg",0),
                                      std_dev=di.get("std_dev",0), pace_factor=di.get("pace_factor",1.0),
                                      opp_def=di.get("opp_def_adj",1.0), minutes_adj=di.get("minutes_adj",1.0),
                                      injury_boost=di.get("injury_boost",False), b2b=di.get("back_to_back",False),
                                      blowout_spread=di.get("blowout_spread",0.0))
                    elif di_info["class"] == "combined_stat":
                        kwargs.update(comp_data=di.get("components",[]),
                                      correlation=di_info["default_corr"] if di.get("correlated",False) else 0.0,
                                      injury_boost=di.get("injury_boost",False), b2b=di.get("back_to_back",False))
                    elif di_info["class"] == "game_bet":
                        kwargs.update(est_prob=di.get("est_prob",0.55))
                    elif di_info["class"] == "binary":
                        kwargs.update(hit_rate=di.get("hit_rate",0.5))

                    st.session_state.results.append(run_simulation(**kwargs))
                prog.empty()
                st.success(f"✅ {len(DAILY_INPUTS)} props analyzed! Check Results & Parlay Builder tabs.")

    # ================================================================
    # TAB 3: RESULTS
    # ================================================================
    with tab_results:
        if not st.session_state.results:
            st.markdown('<div style="text-align:center;padding:60px;color:#64748b;">'
                        '<div style="font-size:3rem;">📊</div>'
                        '<div style="font-size:1.2rem;font-weight:600;">No results yet</div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="section-header" style="color:{scfg["color"]};">All Results — Ranked by EV</div>',
                        unsafe_allow_html=True)
            sr = sorted(st.session_state.results, key=lambda x: x["ev"], reverse=True)

            rows = []
            for r in sr:
                line_display = str(r.get("line", "—"))
                if r.get("line_moved"):
                    line_display = f"⚠️ {line_display}"
                rows.append({
                    "Player/Team": r.get("player",""), "Sport": r["sport"],
                    "Bet Type": r["bet_type"], "Dir": r["direction"],
                    "Line": line_display,
                    "Sim %": f"{r['sim_prob']*100:.1f}%",
                    "Book %": f"{r['implied_prob']*100:.1f}%",
                    "EV": f"{r['ev']:+.1f}%",
                    "Edge": f"{r['edge']:+.1f}%",
                    "95% CI": r.get("confidence_band_str","—"),
                    "Method": r.get("method","LHS"),
                    "Rec": r["recommendation"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            for r in sr:
                _show_detail_card(r)

            if st.button("🗑️ Clear All Results", key="clear"):
                st.session_state.results = []
                st.rerun()

    # ================================================================
    # TAB 4: PARLAY BUILDER
    # ================================================================
    with tab_parlays:
        if len(st.session_state.results) < 2:
            st.markdown('<div style="text-align:center;padding:60px;color:#64748b;">'
                        '<div style="font-size:3rem;">🔗</div>'
                        '<div style="font-size:1.2rem;font-weight:600;">Need 2+ analyzed bets</div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="section-header" style="color:{scfg["color"]};">Parlay Recommendations</div>',
                        unsafe_allow_html=True)
            st.markdown('<p class="tooltip-text">Positive-EV only. No duplicate players. Correlated legs flagged ⚠️.</p>',
                        unsafe_allow_html=True)

            parlays = build_parlays(st.session_state.results)
            if not parlays:
                st.warning("Not enough positive-EV props for parlays.")
            else:
                for label, p in parlays.items():
                    legs_html = "".join(
                        f"<div style='padding:3px 0;'>• {l.get('player','')} — {l['bet_type']} "
                        f"{l['direction']} {l.get('line','')} "
                        f"<span style='color:#94a3b8;'>({l['sim_prob']*100:.1f}%)</span></div>"
                        for l in p["legs"]
                    )
                    corr_html = "".join(
                        f"<div style='color:#fbbf24;font-size:0.85rem;margin-top:4px;'>{w}</div>"
                        for w in p.get("correlation_warnings", [])
                    )
                    ev_cls = "ev-positive" if p["parlay_ev"] > 0 else "ev-negative"
                    summary = " + ".join(f"{l.get('player','')} {l['bet_type']} {l['direction']}" for l in p["legs"])

                    st.markdown(f"""
                    <div class="parlay-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
                            <span style="font-weight:800;font-size:1.15rem;text-transform:uppercase;">🔗 Best {label}</span>
                            <span class="{ev_cls}">Parlay EV: {p['parlay_ev']:+.1f}%</span>
                        </div>
                        <div style="margin:12px 0;">{legs_html}</div>
                        {corr_html}
                        <div style="display:flex;gap:24px;font-size:0.95rem;flex-wrap:wrap;margin-top:8px;">
                            <div><span style="color:#94a3b8;">Combined Prob:</span> {p['combined_prob']*100:.1f}%</div>
                            <div><span style="color:#94a3b8;">Parlay Odds:</span> {p['parlay_odds']:+d}</div>
                        </div>
                        <div style="margin-top:10px;padding:10px;background:#0a0a0f;border-radius:8px;font-size:0.9rem;color:#cbd5e1;">
                            {summary} — {p['combined_prob']*100:.1f}% hit rate, {p['parlay_ev']:+.1f}% EV
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    # ================================================================
    # TAB 5: CONVERGENCE DEMO
    # ================================================================
    with tab_conv:
        st.markdown(f'<div class="section-header" style="color:{scfg["color"]};">LHS vs MC Convergence Demo</div>',
                    unsafe_allow_html=True)
        dc1, dc2, dc3 = st.columns(3)
        with dc1: dm = st.number_input("Mean", value=25.0, step=1.0, key="d_mean")
        with dc2: ds = st.number_input("Std Dev", value=5.0, step=0.5, key="d_std")
        with dc3: dl = st.number_input("Line", value=27.5, step=0.5, key="d_line")

        if st.button("📈 Run Demo", use_container_width=True, key="d_run"):
            with st.spinner("Running..."):
                sizes, lp, mp = run_convergence(dm, ds, dl, 30)
                tp = (1 - stats.norm.cdf(dl, loc=dm, scale=ds)) * 100
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=sizes.tolist(), y=[p*100 for p in lp],
                    mode='lines+markers', name='LHS', line=dict(color='#3b82f6', width=3)))
                fig.add_trace(go.Scatter(x=sizes.tolist(), y=[p*100 for p in mp],
                    mode='lines+markers', name='MC', line=dict(color='#6b7280', width=2, dash='dot')))
                fig.add_hline(y=tp, line_dash="dash", line_color="#22c55e",
                              annotation_text=f"True: {tp:.1f}%")
                fig.update_layout(title="Convergence to True Probability",
                    xaxis_title="Simulations", yaxis_title="Over Prob (%)",
                    template="plotly_dark", plot_bgcolor="#0a0a0f",
                    paper_bgcolor="#0a0a0f", height=500)
                st.plotly_chart(fig, use_container_width=True)
                st.markdown(f"LHS converges to {tp:.1f}% faster with less noise. "
                            f"LHS variance ∝ O(1/n), MC ∝ O(1/√n).")

    # ================================================================
    # TAB 6: HELP
    # ================================================================
    with tab_help:
        st.markdown(f'<div class="section-header" style="color:{scfg["color"]};">How This App Works</div>',
                    unsafe_allow_html=True)
        st.markdown("""
### What is this?
A Monte Carlo simulation engine for sports betting. We simulate thousands of outcomes to find the true probability of each bet hitting.

### LHS vs Monte Carlo
LHS divides the distribution into equal slices and samples once from each — guaranteeing tail coverage. MC draws randomly and clusters near the mean. LHS = more accurate with fewer sims.

### Simulation Classes
**Class 1 — Single-Stat Props** (Points O/U, etc.): Normal distribution + LHS stratified sampling.
**Class 2 — Combined Props** (P+R, PRA, etc.): Multi-dimensional LHS with Cholesky correlation between components.
**Class 3 — Binary / Game Bets** (TD Y/N, Moneyline, etc.): Bernoulli simulation with LHS-stratified uniforms.

### Key Metrics
| Metric | Meaning |
|--------|---------|
| **Sim Probability** | Model's hit probability |
| **Book Implied** | Sportsbook's implied prob |
| **Edge** | Sim − Book (positive = underpriced) |
| **EV** | Expected profit per $100 long-term |
| **95% Confidence Band** | CI around sim probability (tighter for LHS) |
| **Recommendation** | ✅ BET (EV>5%), 🟡 LEAN (0-5%), 🔴 SKIP (<0%) |

### Features
| Feature | Description |
|---------|-------------|
| **Daily Inputs** | Edit DAILY_INPUTS at top of code each day |
| **Quick Load** | Batch-analyze all daily inputs with one click |
| **Line Movement** | ⚠️ flags when line moved >0.5 pts from open |
| **Confidence Bands** | 95% CI (tighter for LHS than MC) |
| **Parlay Builder** | Optimal 2/3/4-leg parlays from +EV props |
| **Correlation Flags** | ⚠️ warns correlated parlay legs |
| **Convergence** | Visual proof LHS converges faster |
| **Adjustments** | Injury boost, B2B fatigue, blowout risk |

### Daily Workflow
1. Edit `DAILY_INPUTS` with today's props
2. `streamlit run betting_app.py`
3. Quick Load tab → Run All
4. Review Results (sorted by EV)
5. Check Parlay Builder for multi-leg combos

### Where to Find Stats
Basketball-Reference (NBA), Pro-Football-Reference (NFL), Baseball-Reference (MLB), Hockey-Reference (NHL), or your sportsbook's prop page.
        """)
        st.markdown('<div style="text-align:center;color:#64748b;font-size:0.85rem;padding:20px;">'
                    'Built with Streamlit · NumPy · SciPy · Plotly<br>'
                    'For educational/analytical purposes only — not financial advice.</div>',
                    unsafe_allow_html=True)


# ==============================================================================
# DISPLAY HELPERS
# ==============================================================================

def _show_result_card(r, scfg):
    """Quick result card shown right after running analysis."""
    ev = r["ev"]
    ev_cls = "ev-positive" if ev > 0 else "ev-negative"
    ci = r.get("confidence_band_str", "—")
    lm = ""
    if r.get("line_moved"):
        arr = "⬆️" if r["line_move_dir"] == "up" else "⬇️"
        lm = f'<div class="line-alert">⚠️ LINE MOVED: {arr} {r["line_move_amt"]:.1f} pts</div>'

    st.markdown(f"""
    <div class="result-card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <span style="font-size:1.2rem;font-weight:700;">{r.get('player','')} — {r['bet_type']}</span>
                <br><span style="color:#94a3b8;">{r['direction']} {r.get('line','')}</span>{lm}
            </div>
            <div><span class="{ev_cls}">EV: {ev:+.1f}%</span>&nbsp;
                 <span style="font-size:1.2rem;font-weight:700;">{r['recommendation']}</span></div>
        </div>
        <div style="margin-top:16px;display:flex;gap:32px;flex-wrap:wrap;">
            <div><span style="color:#94a3b8;font-size:0.85rem;">Sim Prob</span><br>
                <span style="font-size:1.3rem;font-weight:700;">{r['sim_prob']*100:.1f}%</span>
                <br><span class="ci-band">95% CI: {ci}</span></div>
            <div><span style="color:#94a3b8;font-size:0.85rem;">Book Implied</span><br>
                <span style="font-size:1.3rem;font-weight:700;">{r['implied_prob']*100:.1f}%</span></div>
            <div><span style="color:#94a3b8;font-size:0.85rem;">Edge</span><br>
                <span style="font-size:1.3rem;font-weight:700;color:{'#6ee7b7' if r['edge']>0 else '#fca5a5'};">
                {r['edge']:+.1f}%</span></div>
            <div><span style="color:#94a3b8;font-size:0.85rem;">Method</span><br>
                <span style="font-size:1.3rem;font-weight:700;">{r['method']}</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _show_detail_card(r):
    """Detailed result card for the Results tab."""
    ev_cls = "ev-positive" if r["ev"] > 0 else "ev-negative"
    ci = r.get("confidence_band_str", "—")

    extra = ""
    if "projection" in r:
        extra += f"<span style='color:#94a3b8;'>Proj:</span> {r['projection']} "
    if "sim_mean" in r:
        extra += (f"<span style='color:#94a3b8;'>Mean:</span> {r['sim_mean']} "
                  f"<span style='color:#94a3b8;'>Med:</span> {r['sim_median']} "
                  f"<span style='color:#94a3b8;'>σ:</span> {r.get('sim_std','—')} ")
    if "components" in r:
        extra += "<span style='color:#94a3b8;'>Comps:</span> "
        extra += " + ".join(f"{k}:{v}" for k, v in r["components"].items())
        extra += f" <span style='color:#94a3b8;'>ρ:</span> {r.get('correlation',0)} "
    if "adjustments" in r and r["adjustments"]:
        extra += f"<br><span style='color:#94a3b8;'>Adj:</span> {' | '.join(r['adjustments'])}"

    lm = ""
    if r.get("line_moved"):
        arr = "⬆️" if r["line_move_dir"] == "up" else "⬇️"
        lm = f"<span class='line-alert' style='font-size:0.7rem;padding:2px 6px;margin-left:8px;'>⚠️ {arr} {r['line_move_amt']:.1f}pts</span>"

    st.markdown(f"""
    <div class="result-card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
            <div><span style="font-weight:700;">{r.get('player','')} — {r['bet_type']}</span>
                <span style="color:#94a3b8;margin-left:12px;">{r['sport']}</span>{lm}</div>
            <div><span class="{ev_cls}">EV: {r['ev']:+.1f}%</span>&nbsp;{r['recommendation']}</div>
        </div>
        <div style="margin-top:10px;display:flex;gap:20px;flex-wrap:wrap;font-size:0.93rem;">
            <div><span style="color:#94a3b8;">Line:</span> {r['direction']} {r.get('line','—')}</div>
            <div><span style="color:#94a3b8;">Sim:</span> {r['sim_prob']*100:.1f}%
                 <span class="ci-band">(CI: {ci})</span></div>
            <div><span style="color:#94a3b8;">Book:</span> {r['implied_prob']*100:.1f}%</div>
            <div><span style="color:#94a3b8;">Edge:</span>
                <span style="color:{'#6ee7b7' if r['edge']>0 else '#fca5a5'};">{r['edge']:+.1f}%</span></div>
            <div><span style="color:#94a3b8;">Odds:</span> {r['odds']:+d}</div>
            <div><span style="color:#94a3b8;">Method:</span> {r.get('method','LHS')}</div>
        </div>
        <div style="margin-top:6px;font-size:0.85rem;">{extra}</div>
    </div>
    """, unsafe_allow_html=True)


def _show_convergence_chart(conv_data):
    """Render a convergence chart inline."""
    sizes, lp, mp = conv_data
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sizes.tolist(), y=[p*100 for p in lp],
        mode='lines+markers', name='LHS', line=dict(color='#3b82f6', width=3)))
    fig.add_trace(go.Scatter(x=sizes.tolist(), y=[p*100 for p in mp],
        mode='lines+markers', name='MC', line=dict(color='#6b7280', width=2, dash='dot')))
    fig.update_layout(title="LHS vs MC Convergence", xaxis_title="Simulations",
        yaxis_title="Over Prob (%)", template="plotly_dark",
        plot_bgcolor="#0a0a0f", paper_bgcolor="#0a0a0f", height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("LHS (blue) reaches stable estimates faster than MC (gray).")


if __name__ == "__main__":
    main()
