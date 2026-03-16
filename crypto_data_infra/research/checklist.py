"""
research/checklist.py — Research Gate: GO / NO-GO Decision

Automated pass/warn/fail checks before entering paper trading.
Evaluates: OOS Sharpe, Max DD, DSR, cost-adjusted returns, regime robustness.

Usage:
    report = research_gate(backtest_result, wf_results, dsr, mc_results, cost_analysis)
"""
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class CheckResult:
    name: str
    status: str   # "PASS", "WARN", "FAIL"
    value: str
    threshold: str
    note: str = ""


@dataclass
class GateReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def decision(self) -> str:
        statuses = [c.status for c in self.checks]
        if any(s == "FAIL" for s in statuses):
            return "NO-GO"
        elif any(s == "WARN" for s in statuses):
            return "REVIEW"
        return "GO"

    def summary(self) -> str:
        lines = [f"\n{'='*60}",
                 f"  RESEARCH GATE: {self.decision}",
                 f"{'='*60}"]

        for c in self.checks:
            icon = {"PASS": "[OK]", "WARN": "[!!]", "FAIL": "[XX]"}[c.status]
            lines.append(f"  {icon} {c.name:<30} {c.value:<15} (need {c.threshold})")
            if c.note:
                lines.append(f"       {c.note}")

        n_pass = sum(1 for c in self.checks if c.status == "PASS")
        n_warn = sum(1 for c in self.checks if c.status == "WARN")
        n_fail = sum(1 for c in self.checks if c.status == "FAIL")
        lines.append(f"{'='*60}")
        lines.append(f"  {n_pass} passed, {n_warn} warnings, {n_fail} failed")
        lines.append(f"  Decision: {self.decision}")
        lines.append(f"{'='*60}\n")
        return "\n".join(lines)


def research_gate(backtest_result=None,
                  wf_results=None,
                  dsr: float | None = None,
                  mc_results: dict | None = None,
                  cost_analysis: dict | None = None) -> GateReport:
    """
    Run all research gate checks and return a GO/NO-GO report.

    Args:
        backtest_result: BacktestResult from best parameter combo
        wf_results: DataFrame from walk_forward()
        dsr: Deflated Sharpe Ratio (0-1)
        mc_results: dict from monte_carlo()
        cost_analysis: dict from cost_adjusted_analysis()
    """
    report = GateReport()

    # ── 1. OOS Sharpe Ratio ──
    if wf_results is not None and not wf_results.empty:
        avg_oos_sharpe = wf_results["oos_sharpe"].mean()
        report.checks.append(CheckResult(
            name="OOS Sharpe (avg)",
            status=_rate(avg_oos_sharpe, good=0.7, warn=0.3),
            value=f"{avg_oos_sharpe:.3f}",
            threshold=">= 0.7",
        ))

        # IS/OOS Ratio
        avg_ratio = wf_results["is_oos_ratio"].mean()
        if avg_ratio < 0.3:
            ratio_status = "FAIL"
        elif avg_ratio > 1.0:
            ratio_status = "WARN"
        else:
            ratio_status = "PASS"
        report.checks.append(CheckResult(
            name="IS/OOS Sharpe Ratio",
            status=ratio_status,
            value=f"{avg_ratio:.3f}",
            threshold="0.3 - 1.0",
            note="<0.3 = overfit, >1.0 = lucky OOS or small IS",
        ))

    # ── 2. IS Backtest Metrics ──
    if backtest_result is not None:
        report.checks.append(CheckResult(
            name="IS Sharpe",
            status=_rate(backtest_result.sharpe, good=1.0, warn=0.5),
            value=f"{backtest_result.sharpe:.3f}",
            threshold=">= 1.0",
        ))

        report.checks.append(CheckResult(
            name="Max Drawdown",
            status=_rate(-abs(backtest_result.max_dd), good=-0.25, warn=-0.40),
            value=f"{backtest_result.max_dd:.2%}",
            threshold="<= 25%",
        ))

        report.checks.append(CheckResult(
            name="Profit Factor",
            status=_rate(backtest_result.profit_factor, good=1.3, warn=1.0),
            value=f"{backtest_result.profit_factor:.3f}",
            threshold=">= 1.3",
        ))

        report.checks.append(CheckResult(
            name="Total Trades",
            status=_rate(backtest_result.total_trades, good=100, warn=50),
            value=str(backtest_result.total_trades),
            threshold=">= 100",
        ))

    # ── 3. Deflated Sharpe Ratio ──
    if dsr is not None:
        report.checks.append(CheckResult(
            name="Deflated Sharpe Ratio",
            status=_rate(dsr, good=0.5, warn=0.3),
            value=f"{dsr:.3f}",
            threshold=">= 0.5",
            note="Adjusts for multiple hypothesis testing",
        ))

    # ── 4. Monte Carlo ──
    if mc_results:
        prob_pos = float(mc_results.get("prob_positive", "0%").strip("%")) / 100
        report.checks.append(CheckResult(
            name="MC Prob Positive",
            status=_rate(prob_pos, good=0.7, warn=0.5),
            value=mc_results.get("prob_positive", "N/A"),
            threshold=">= 70%",
        ))

        mc_p5_sharpe = mc_results.get("p5_sharpe", 0)
        report.checks.append(CheckResult(
            name="MC Sharpe 5th Percentile",
            status=_rate(mc_p5_sharpe, good=0.0, warn=-0.5),
            value=str(mc_p5_sharpe),
            threshold=">= 0",
            note="Worst-case Sharpe across 1000 paths",
        ))

    # ── 5. Cost Viability ──
    if cost_analysis:
        viable = cost_analysis.get("viable", False)
        report.checks.append(CheckResult(
            name="Cost-Adjusted Viable",
            status="PASS" if viable else "FAIL",
            value="Yes" if viable else "No",
            threshold="Viable after costs",
            note=f"Cost/trade: {cost_analysis.get('cost_per_trade', 'N/A')}",
        ))

    logger.info(report.summary())
    return report


def _rate(value: float, good: float, warn: float) -> str:
    """Rate a metric: PASS if >= good, WARN if >= warn, else FAIL."""
    if value >= good:
        return "PASS"
    elif value >= warn:
        return "WARN"
    return "FAIL"
