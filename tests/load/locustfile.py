"""
Load testing configuration using Locust.

Run with: locust -f tests/load/locustfile.py --host=http://localhost:8000
"""

import random
import uuid
from locust import HttpUser, task, between, events
from locust.runners import MasterRunner


# =============================================================================
# Sample Data
# =============================================================================

SAMPLE_QUERIES = {
    "medical_literature": [
        "What is metformin used for?",
        "How does lisinopril work?",
        "What drug class is amlodipine?",
        "What are the indications for omeprazole?",
        "Explain the mechanism of action of aspirin",
        "What is the half-life of ibuprofen?",
        "What conditions is atorvastatin prescribed for?",
        "How does insulin work in the body?",
    ],
    "drug_safety": [
        "What are the interactions between warfarin and aspirin?",
        "What are the side effects of metformin?",
        "Is ibuprofen safe during pregnancy?",
        "What drugs interact with lisinopril?",
        "What are the contraindications for metoprolol?",
        "Can I take acetaminophen with ibuprofen?",
        "What are the adverse effects of statins?",
        "Is metformin safe for kidney disease?",
    ],
    "clinical_decision": [
        "What is the recommended dose of metformin for type 2 diabetes?",
        "What monitoring is needed for warfarin therapy?",
        "What is first-line treatment for hypertension?",
        "How should I adjust insulin dose for high blood sugar?",
        "What is the loading dose for digoxin?",
        "When should I recheck A1C after starting metformin?",
        "What is the target INR for atrial fibrillation?",
        "How do I titrate ACE inhibitors?",
    ],
    "chat": [
        "Hello",
        "What can you help me with?",
        "Thank you",
        "How does this system work?",
        "Can you explain your capabilities?",
    ],
}


def get_random_query() -> tuple[str, str]:
    """Get a random query and its category."""
    category = random.choice(list(SAMPLE_QUERIES.keys()))
    query = random.choice(SAMPLE_QUERIES[category])
    return query, category


# =============================================================================
# User Classes
# =============================================================================

class MedicalIntelligenceUser(HttpUser):
    """
    Simulates a typical user of the Medical Intelligence system.

    Behavior:
    - Creates a session
    - Submits multiple queries
    - Occasionally provides feedback
    - Waits between requests
    """

    wait_time = between(1, 5)  # Wait 1-5 seconds between tasks
    session_id = None

    def on_start(self):
        """Create session on user start."""
        response = self.client.post("/sessions", json={})
        if response.status_code == 200:
            self.session_id = response.json().get("session_id")

    @task(10)
    def submit_query(self):
        """Submit a medical query (most common task)."""
        query, category = get_random_query()

        response = self.client.post(
            "/query",
            json={
                "query": query,
                "session_id": self.session_id,
                "include_citations": random.choice([True, False]),
            },
            name=f"/query [{category}]",
        )

        if response.status_code == 200:
            data = response.json()
            # Occasionally submit feedback
            if random.random() < 0.3:
                self.client.post(
                    "/query/feedback",
                    json={
                        "query_id": data.get("query_id", "unknown"),
                        "rating": random.randint(3, 5),
                        "helpful": random.choice([True, True, True, False]),
                    },
                    name="/query/feedback",
                )

    @task(2)
    def check_health(self):
        """Check API health."""
        self.client.get("/health", name="/health")

    @task(1)
    def get_session_history(self):
        """Get session history."""
        if self.session_id:
            self.client.get(
                f"/sessions/{self.session_id}/history",
                name="/sessions/[id]/history",
            )

    @task(1)
    def get_examples(self):
        """Get query examples."""
        self.client.get("/query/examples", name="/query/examples")


class HighVolumeUser(HttpUser):
    """
    Simulates high-volume API usage for stress testing.

    Submits queries rapidly without waiting.
    """

    wait_time = between(0.1, 0.5)  # Very short wait

    @task
    def rapid_query(self):
        """Submit queries rapidly."""
        query, category = get_random_query()

        self.client.post(
            "/query",
            json={"query": query},
            name=f"/query [rapid-{category}]",
        )


class SessionIntensiveUser(HttpUser):
    """
    Simulates session-intensive usage patterns.

    Creates many sessions and manages them actively.
    """

    wait_time = between(0.5, 2)
    sessions = []

    @task(5)
    def create_and_use_session(self):
        """Create a new session and use it."""
        # Create session
        response = self.client.post("/sessions", json={})
        if response.status_code == 200:
            session_id = response.json().get("session_id")
            self.sessions.append(session_id)

            # Submit query
            query, _ = get_random_query()
            self.client.post(
                "/query",
                json={
                    "query": query,
                    "session_id": session_id,
                },
                name="/query [new session]",
            )

    @task(3)
    def reuse_session(self):
        """Reuse an existing session."""
        if self.sessions:
            session_id = random.choice(self.sessions)
            query, _ = get_random_query()

            self.client.post(
                "/query",
                json={
                    "query": query,
                    "session_id": session_id,
                },
                name="/query [reuse session]",
            )

    @task(1)
    def cleanup_sessions(self):
        """Clean up old sessions."""
        if len(self.sessions) > 10:
            session_id = self.sessions.pop(0)
            self.client.delete(
                f"/sessions/{session_id}",
                name="/sessions/[id] DELETE",
            )


# =============================================================================
# Event Hooks
# =============================================================================

@events.init.add_listener
def on_locust_init(environment, **kwargs):
    """Initialize Locust environment."""
    if isinstance(environment.runner, MasterRunner):
        print("Running in distributed mode (master)")


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    """Actions before test starts."""
    print("Load test starting...")
    print(f"Target host: {environment.host}")


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    """Actions after test stops."""
    print("Load test completed")

    # Print summary statistics
    stats = environment.stats
    print(f"\nTotal requests: {stats.total.num_requests}")
    print(f"Total failures: {stats.total.num_failures}")
    print(f"Average response time: {stats.total.avg_response_time:.2f}ms")
    print(f"Requests per second: {stats.total.total_rps:.2f}")


# =============================================================================
# Custom Load Shapes
# =============================================================================

class StagesShape:
    """
    Custom load shape with defined stages.

    Usage: locust -f locustfile.py --host=... --headless --users 100 --spawn-rate 10
    """

    stages = [
        {"duration": 60, "users": 10, "spawn_rate": 2},   # Warm up
        {"duration": 120, "users": 50, "spawn_rate": 5},  # Ramp up
        {"duration": 180, "users": 100, "spawn_rate": 10}, # Peak load
        {"duration": 60, "users": 50, "spawn_rate": 5},   # Ramp down
        {"duration": 30, "users": 10, "spawn_rate": 2},   # Cool down
    ]

    def tick(self):
        """Return current stage configuration."""
        run_time = self.get_run_time()

        for stage in self.stages:
            if run_time < stage["duration"]:
                return (stage["users"], stage["spawn_rate"])
            run_time -= stage["duration"]

        return None


# =============================================================================
# Benchmarking Tasks
# =============================================================================

class BenchmarkUser(HttpUser):
    """
    User for benchmarking specific endpoints.

    Useful for measuring baseline performance.
    """

    wait_time = between(0.1, 0.3)

    @task
    def benchmark_health(self):
        """Benchmark health endpoint (should be fast)."""
        self.client.get("/health/live", name="/health/live [benchmark]")

    @task
    def benchmark_simple_query(self):
        """Benchmark simple chat query."""
        self.client.post(
            "/query",
            json={"query": "Hello"},
            name="/query [chat benchmark]",
        )

    @task
    def benchmark_complex_query(self):
        """Benchmark complex medical query."""
        self.client.post(
            "/query",
            json={
                "query": "What are all the drug interactions between warfarin, aspirin, and metformin?",
                "include_citations": True,
            },
            name="/query [complex benchmark]",
        )
