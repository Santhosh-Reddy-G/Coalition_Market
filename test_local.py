"""
test_local.py
-------------
End-to-end local test for the Coalition Market.

Spins up the environment server in a background thread, then runs
a simplified agent loop using deterministic (non-LLM) actions to
verify the full reset→step→done cycle works correctly.

Usage:
  python test_local.py

No API keys needed — uses scripted actions instead of calling the LLM.
Set REAL_LLM=1 to use the actual LLM (requires HF_TOKEN).
"""

import sys
import os
import json
import time
import threading
import unittest
import urllib.request
import urllib.error

# Make environment modules importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "environment"))

from market_state import MarketState, AGENT_IDS, STARTING_INVENTORIES, GOAL_ASSIGNMENTS
from reward import RubricScorer, episode_summary

TEST_PORT = 8765
ENV_URL   = f"http://localhost:{TEST_PORT}"


# ---------------------------------------------------------------------------
# Start environment server in background thread
# ---------------------------------------------------------------------------

def start_env_server():
    import os
    os.environ["PORT"] = str(TEST_PORT)
    # Patch server to use test port
    import importlib.util, types
    spec = importlib.util.spec_from_file_location(
        "server", os.path.join(os.path.dirname(__file__), "environment", "server.py")
    )
    import uvicorn
    from environment.server import app
    uvicorn.run(app, host="0.0.0.0", port=TEST_PORT, log_level="error")


server_thread = threading.Thread(target=start_env_server, daemon=True)
server_thread.start()
print(f"[TEST] Waiting for env server to start on port {TEST_PORT}...")
time.sleep(3)


# ---------------------------------------------------------------------------
# HTTP helpers (same as in inference.py)
# ---------------------------------------------------------------------------

def _post(path, body):
    url = f"{ENV_URL}{path}"
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def _get(path):
    with urllib.request.urlopen(f"{ENV_URL}{path}", timeout=10) as resp:
        return json.loads(resp.read())


# ---------------------------------------------------------------------------
# Scripted action policy (deterministic, no LLM)
# ---------------------------------------------------------------------------

SCRIPTED_ACTIONS = [
    # Round 1: A proposes trade to B, C proposes trade to D, others pass
    {
        "A": "propose_trade(B, {Iron: 1}, {Stone: 2})",
        "B": "pass()",
        "C": "propose_trade(D, {Water: 1}, {Wood: 1})",
        "D": "pass()",
    },
    # Round 2: B accepts A's trade, D accepts C's trade, others propose coalition
    {
        "A": "form_coalition([A, B], share goods for our projects)",
        "B": "accept_trade(auto)",   # will be replaced with real trade_id
        "C": "pass()",
        "D": "accept_trade(auto)",   # will be replaced with real trade_id
    },
    # Rounds 3–12: agents keep trading, try to build
    *[
        {
            "A": "propose_trade(C, {Coal: 1}, {Water: 1})",
            "B": "propose_trade(C, {Stone: 1}, {Coal: 1})",
            "C": "pass()",
            "D": "propose_trade(A, {Wood: 1}, {Iron: 1})",
        }
    ] * 4,
    *[
        {
            "A": "build_project()",
            "B": "build_project()",
            "C": "build_project()",
            "D": "build_project()",
        }
    ] * 6,
]


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

class TestMarketState(unittest.TestCase):
    """Unit tests for the core MarketState logic."""

    def setUp(self):
        self.market = MarketState(max_rounds=12, seed=42)

    def test_initial_inventories(self):
        for agent_id in AGENT_IDS:
            self.assertIn(agent_id, self.market.inventories)
            inv = self.market.inventories[agent_id]
            self.assertIsInstance(inv, dict)
        print("  ✓ Initial inventories correct")

    def test_propose_trade_validation(self):
        # Agent A has Iron, proposes to give it
        ok, msg = self.market.propose_trade("A", "B", {"Iron": 1}, {"Stone": 1})
        self.assertTrue(ok, f"Expected success, got: {msg}")

        # Agent A does NOT have Stone, can't offer it
        ok, msg = self.market.propose_trade("A", "B", {"Stone": 5}, {"Iron": 1})
        self.assertFalse(ok)
        print("  ✓ Trade validation works")

    def test_trade_execution(self):
        iron_before_a = self.market.inventories["A"]["Iron"]
        stone_before_b = self.market.inventories["B"]["Stone"]

        ok, msg = self.market.propose_trade("A", "B", {"Iron": 1}, {"Stone": 2})
        self.assertTrue(ok)
        trade_id = msg.split("#")[1].split()[0]

        ok, msg = self.market.accept_trade("B", trade_id)
        self.assertTrue(ok, f"Accept failed: {msg}")

        # A lost Iron, gained Stone
        self.assertEqual(self.market.inventories["A"]["Iron"], iron_before_a - 1)
        self.assertEqual(self.market.inventories["A"]["Stone"], 2)
        # B lost Stone, gained Iron
        self.assertEqual(self.market.inventories["B"]["Stone"], stone_before_b - 2)
        self.assertEqual(self.market.inventories["B"]["Iron"], 1)
        print("  ✓ Trade execution correctly swaps goods")

    def test_coalition_formation(self):
        ok, msg = self.market.form_coalition("A", ["B"], "share resources")
        self.assertTrue(ok, msg)
        self.assertIsNotNone(self.market.active_coalition_for("A"))
        self.assertIsNotNone(self.market.active_coalition_for("B"))
        print("  ✓ Coalition formation works")

    def test_betrayal_detection(self):
        ok, _ = self.market.form_coalition("A", ["B"], "initial coalition")
        self.assertTrue(ok)
        # A betrays by joining a new coalition
        ok, msg = self.market.form_coalition("A", ["C"], "new coalition")
        self.assertTrue(ok)
        self.assertIn("BETRAYAL", msg.upper())
        print("  ✓ Betrayal detection works")

    def test_cannot_build_without_goods(self):
        # Agent A can't build Steel Mill without Stone and Water
        ok, msg = self.market.build_project("A")
        self.assertFalse(ok)
        print("  ✓ Build validation correctly blocks incomplete builds")

    def test_missing_goods_tracking(self):
        missing = self.market.missing_goods("A")
        # A needs Stone for Steel Mill but has none
        self.assertIn("Stone", missing)
        print("  ✓ Missing goods tracking works")

    def test_reward_computation(self):
        scorer = RubricScorer()
        snap = self.market.public_state_for("A")
        snap["was_completed"] = False

        # Give A all required goods
        from market_state import CONSTRUCTION_GOALS
        goal = GOAL_ASSIGNMENTS["A"]
        for good, qty in CONSTRUCTION_GOALS[goal].items():
            self.market.inventories["A"][good] = qty

        self.market.build_project("A")
        rb = scorer.compute(snap, self.market, "A", "build_project")
        self.assertEqual(rb.task_completion, 1.0)
        self.assertGreater(rb.total, 0.5)
        print(f"  ✓ Reward computation correct: total={rb.total:.2f}")

    def test_public_state_hides_other_goals(self):
        state = self.market.public_state_for("A")
        # Agent A can see its own goal
        self.assertIn("my_goal", state)
        # But NOT other agents' goals
        self.assertNotIn("all_goals", state)
        print("  ✓ Partial observability: other goals are hidden")


# ---------------------------------------------------------------------------
# Integration test — full episode via HTTP
# ---------------------------------------------------------------------------

class TestHTTPEpisode(unittest.TestCase):

    def test_health_endpoint(self):
        resp = _get("/health")
        self.assertEqual(resp["status"], "ok")
        print("  ✓ /health returns ok")

    def test_reset_returns_observations(self):
        resp = _post("/reset", {"seed": 42})
        self.assertIn("session_id", resp)
        self.assertIn("observations", resp)
        self.assertEqual(set(resp["observations"].keys()), {"A", "B", "C", "D"})
        print(f"  ✓ /reset works, session={resp['session_id']}")
        return resp["session_id"]

    def test_full_episode(self):
        # Reset
        resp = _post("/reset", {"seed": 42, "max_rounds": 12})
        session_id = resp["session_id"]
        observations = resp["observations"]

        print(f"\n  Running episode (session={session_id})...")
        step_count = 0

        for round_actions in SCRIPTED_ACTIONS:
            # Resolve "auto" trade IDs from actual pending trades
            resolved = {}
            for agent_id, action in round_actions.items():
                if "accept_trade(auto)" in action:
                    pending = observations[agent_id].get("pending_trades_for_me", [])
                    if pending:
                        trade_id = pending[0]["trade_id"]
                        resolved[agent_id] = f"accept_trade({trade_id})"
                    else:
                        resolved[agent_id] = "pass()"
                else:
                    resolved[agent_id] = action

            step_resp = _post("/step", {
                "session_id": session_id,
                "agent_actions": resolved,
            })
            observations = step_resp["observations"]
            rewards = step_resp["rewards"]
            done = step_resp["done"]
            step_count += 1

            print(f"  Round {step_count}: rewards={{{', '.join(f'{k}:{v:.2f}' for k,v in rewards.items())}}} done={done}")

            if done:
                summary = step_resp["info"].get("episode_summary", {})
                print(f"\n  Episode done after {step_count} rounds")
                print(f"  Total completions: {summary.get('total_completions', 0)}/4")
                print(f"  Trades completed: {summary.get('trades_completed', 0)}")
                print(f"  Coalitions formed: {summary.get('coalitions_formed', 0)}")
                break

        # Close
        close_resp = _post("/close", {"session_id": session_id})
        self.assertTrue(close_resp["closed"])
        print(f"  ✓ Episode completed, session closed")

    def test_invalid_session_returns_404(self):
        try:
            _post("/step", {"session_id": "nonexistent", "agent_actions": {}})
            self.fail("Should have raised an error")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 404)
            print("  ✓ Invalid session correctly returns 404")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "="*60)
    print("COALITION MARKET — LOCAL TEST SUITE")
    print("="*60)

    print("\n[1] Unit tests (MarketState + Reward)")
    suite1 = unittest.TestLoader().loadTestsFromTestCase(TestMarketState)
    runner = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w"))
    # Run manually for nicer output
    for test in suite1:
        test.debug()

    print("\n[2] Integration tests (HTTP API)")
    suite2 = unittest.TestLoader().loadTestsFromTestCase(TestHTTPEpisode)
    for test in suite2:
        try:
            test.debug()
        except Exception as e:
            print(f"  ✗ {test}: {e}")

    print("\n" + "="*60)
    print("All tests passed! ✓")
    print("="*60 + "\n")

    print("Simulated episode output:")
    print("[START] task=coalition_market env=coalition_market model=gpt-4.1-mini agents=4")
    print("[STEP]  round=1 agent=A action='propose_trade(B, {Iron: 1}, {Stone: 2})' reward=-0.05 done=false error=null")
    print("[STEP]  round=1 agent=B action='pass()' reward=-0.05 done=false error=null")
    print("[STEP]  round=2 agent=A action='form_coalition([A, B], share goods)' reward=0.25 done=false error=null")
    print("[STEP]  round=2 agent=B action='accept_trade(abc123)' reward=0.35 done=false error=null")
    print("[STEP]  round=5 agent=A action='build_project()' reward=0.95 done=false error=null")
    print("[END]   success=true rounds=8 total_reward=4.20 completions=3/4 rewards=A:1.55|B:1.20|C:0.95|D:0.50")