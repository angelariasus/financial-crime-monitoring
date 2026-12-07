"""Headless captures of the investigator desk for the README, with Playwright (Chromium).

Runs in Playwright's image (the `screenshots` compose service) against the desk in bundle
mode, so the pictures show the bundle's pseudonymised identifiers only. Each page is opened by
its URL, and captured once Streamlit has finished running the script, no spinner is left and
the graph view's iframe has laid out its graph.

    docker compose --profile desk up -d desk-bundle
    docker compose --profile screenshots run --rm screenshots
"""

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]


def settle(page: Page, *, graph: bool, timeout_s: float = 120.0) -> None:
    """Wait until the app is idle: no running script, no spinner, the graph drawn."""
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=timeout_s * 1000)
    deadline = time.monotonic() + timeout_s
    quiet = 0
    while time.monotonic() < deadline:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        spinners = page.locator('[data-testid="stSpinner"]').count()
        skeletons = page.locator('[data-testid="stSkeleton"]').count()
        quiet = quiet + 1 if running == spinners == skeletons == 0 else 0
        if quiet >= 4:
            break
        time.sleep(0.5)
    else:
        raise TimeoutError(f"{page.url} did not settle")
    if graph:
        frame = page.frame_locator("iframe").first
        frame.locator("canvas").first.wait_for(timeout=timeout_s * 1000)
        time.sleep(6)  # the force-directed layout animates for a few seconds
    time.sleep(1)


def capture(page: Page, url: str, path: Path, *, graph: bool, height: int) -> None:
    page.set_viewport_size({"width": 1440, "height": height})
    page.goto(url, wait_until="networkidle")
    settle(page, graph=graph)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(path), full_page=False)
    print(f"captured {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--bundle", type=Path, default=ROOT / "app" / "bundle")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--dataset", default="HI-Small")
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    document = json.loads(
        (args.bundle / manifest["datasets"][args.dataset]["file"]).read_text(encoding="utf-8")
    )
    case = document["cases"][0]
    views = [
        ("desk_queue", {"page": "Queue"}, False, 1100),
        ("desk_case", {"page": "Case", "case": case["case_id"]}, True, 2300),
        ("desk_account", {"page": "Account", "account": case["account_key"]}, True, 2050),
        ("desk_investigate", {"page": "Investigate", "case": case["case_id"]}, True, 1300),
        ("desk_monitoring", {"page": "Monitoring"}, False, 1700),
    ]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(device_scale_factor=1)
        for name, params, graph, height in views:
            query = urlencode({**params, "dataset": args.dataset})
            capture(
                page, f"{args.url}/?{query}", args.out / f"{name}.png", graph=graph, height=height
            )
        browser.close()


if __name__ == "__main__":
    main()
