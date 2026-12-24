# Smoke test: render every page of app.py via Streamlit's AppTest and assert
# no exception is raised.   python test_app.py
from streamlit.testing.v1 import AppTest

PAGES = ["This Season", "Live Games", "Predict", "Me vs The BOBs", "Teams", "Track Record", "Betting Lab",
         "BOB vs B vs I"]

for page in PAGES:
    at = AppTest.from_file("app.py", default_timeout=180)
    at.run()
    assert not at.exception, f"first load failed: {at.exception}"
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, f"{page} raised: {at.exception}"
    print(f"  OK: {page}")

at = AppTest.from_file("app.py", default_timeout=180)
at.query_params["page"] = "privacy"
at.run()
assert not at.exception and at.title[0].value == "Privacy policy" and not at.sidebar.radio
print("  OK: privacy")

print("ALL PAGES RENDER WITHOUT EXCEPTION")
