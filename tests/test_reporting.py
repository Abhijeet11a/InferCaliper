"""Offline scientific reports."""

from infercaliper.measurements import Record
from infercaliper.reporting import render


def sample() -> Record:
    return {
        "id": "abc",
        "status": "complete",
        "compatibility": {
            "hardware": {"cpu": "<script>alert(1)</script>|[x](url)"},
            "workload": {"seed": 42},
            "baseline": "backend-default",
        },
        "summary": {},
        "attempts": [],
    }


def test_empty_report_escapes_metadata() -> None:
    for fmt in ("html", "markdown"):
        page = render(sample(), fmt)
        assert "<script" not in page
        if fmt == "markdown":
            assert "[x](url)" not in page
        else:
            assert "<a " not in page
        assert "<svg" not in page and "No measurements" in page
        assert page == render(sample(), fmt)


def test_report_plots_only_observed_data() -> None:
    run = sample()
    stats = {"median": 120.25, "n": 1, "median_ci95": None, "mad": 0}
    run["summary"] = {
        "backend": {"measurement": {"decode": {"tokens_per_second": stats}}}
    }
    run["attempts"] = [
        {
            "status": "ok",
            "kind": "decode",
            "phase": "measurement",
            "backend_seconds": 0.5,
            "tokens_per_second": 120.25,
            "observed_peak_system_ram_unavailable_bytes": 2**30,
        },
        {
            "status": "ok",
            "kind": "decode",
            "phase": "warmup",
            "tokens_per_second": 9999,
        },
        {
            "status": "failed",
            "kind": "decode",
            "phase": "measurement",
            "tokens_per_second": 8888,
        },
    ]
    page = render(run, "html")
    assert 'role="img"' in page and "120.25" in page and "failed" in page
    assert "9999" not in page and "8888" not in page
    assert "System RAM" in page and "Step time" in page
    assert "GPU layers" not in page
    assert "120.25" in render(run, "markdown")


def test_optimizer_evidence() -> None:
    run = sample()
    run["compatibility"]["optimization"] = {"objective": "decode"}
    run["summary"] = {
        "search": {"random": [{"score": 12}, {"score": None}, {"score": 10}]},
        "confirmation": [
            {
                "index": 2,
                "decode": 0.012,
                "prefill": 0.007,
                "peaks": {"gpu_utilization_pct": 80},
            },
            {"index": 4, "decode": 0.014, "prefill": 0.009},
        ],
        "pareto": [2],
    }
    page = render(run, "html")
    assert "(1, 12) · (2, 12) · (3, 12)" in page
    assert "(12, 7)" in page and "(14, 9)" not in page
    assert "GPU use (%)" in page
