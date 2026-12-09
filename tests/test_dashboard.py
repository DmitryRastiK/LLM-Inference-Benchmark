from pathlib import Path


def test_dashboard_launches_with_empty_directory(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(
        "from pathlib import Path\nfrom llm_bench.dashboard import main\n"
        f"main(Path({str(tmp_path)!r}))\n"
    )
    app.run()
    assert not app.exception
    assert "нет сохранённых прогонов" in app.warning[0].value
