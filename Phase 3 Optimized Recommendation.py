# ==========================================================
# Phase 3: Optimized Recommendation System
# ==========================================================
# Enhancements:
# 1. Incremental graph updates to avoid full rebuilds.
# 2. Caching of recommendations for repeated queries.
# 3. Efficient data structures to handle large datasets.
# 4. Stress testing for scalability evaluation.
# ==========================================================

from collections import defaultdict
import random
import time

# ==========================================================
# 1. USER-PRODUCT STORE (HASH TABLE WITH CACHING)
# ==========================================================

class UserProductStore:
    def __init__(self):
        self.user_data = {}
        # Cache user recommendations to avoid recomputation
        self.recommendation_cache = {}

    def add_user(self, user_id):
        if user_id not in self.user_data:
            self.user_data[user_id] = set()
            self.recommendation_cache.pop(user_id, None)  # clear cache

    def add_interaction(self, user_id, product):
        self.add_user(user_id)
        if product not in self.user_data[user_id]:
            self.user_data[user_id].add(product)
            self.recommendation_cache.pop(user_id, None)  # clear cache

    def remove_interaction(self, user_id, product):
        if user_id in self.user_data and product in self.user_data[user_id]:
            self.user_data[user_id].remove(product)
            self.recommendation_cache.pop(user_id, None)  # clear cache

    def get_user_products(self, user_id):
        return self.user_data.get(user_id, set())


# ==========================================================
# 2. PRODUCT GRAPH (INCREMENTAL CO-OCCURRENCE GRAPH)
# ==========================================================

class ProductGraph:
    def __init__(self):
        self.graph = defaultdict(dict)

    def add_edge(self, p1, p2):
        self.graph[p1][p2] = self.graph[p1].get(p2, 0) + 1
        self.graph[p2][p1] = self.graph[p2].get(p1, 0) + 1

    def remove_edge(self, p1, p2):
        # Safely decrement or remove edge
        if p2 in self.graph[p1]:
            self.graph[p1][p2] -= 1
            if self.graph[p1][p2] <= 0:
                del self.graph[p1][p2]
        if p1 in self.graph[p2]:
            self.graph[p2][p1] -= 1
            if self.graph[p2][p1] <= 0:
                del self.graph[p2][p1]

    def build_from_user_data(self, user_data):
        """Initial build from scratch"""
        self.graph.clear()
        for products in user_data.values():
            products = list(products)
            for i in range(len(products)):
                for j in range(i + 1, len(products)):
                    self.add_edge(products[i], products[j])

    def update_graph_incrementally(self, user_id, old_products, new_products):
        """Update graph only for changes in user interactions"""
        removed = old_products - new_products
        added = new_products - old_products

        for p1 in removed:
            for p2 in old_products:
                if p1 != p2:
                    self.remove_edge(p1, p2)

        for p1 in added:
            for p2 in new_products:
                if p1 != p2:
                    self.add_edge(p1, p2)

    def get_neighbors(self, product):
        return self.graph.get(product, {})


# ==========================================================
# 3. RECOMMENDATION ENGINE (WITH CACHING)
# ==========================================================

class RecommendationEngine:
    def __init__(self, user_store, product_graph):
        self.user_store = user_store
        self.product_graph = product_graph

    def recommend(self, user_id, top_n=5):
        # Return cached result if available
        if user_id in self.user_store.recommendation_cache:
            return self.user_store.recommendation_cache[user_id]

        user_products = self.user_store.get_user_products(user_id)
        if not user_products:
            return []

        scores = defaultdict(int)
        for product in user_products:
            neighbors = self.product_graph.get_neighbors(product)
            for neighbor, weight in neighbors.items():
                if neighbor not in user_products:
                    scores[neighbor] += weight

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        recommendations = ranked[:top_n]

        # Cache result
        self.user_store.recommendation_cache[user_id] = recommendations
        return recommendations


# ==========================================================
# 4. STRESS TESTING AND SCALABILITY
# ==========================================================

def generate_large_dataset(num_users=1000, num_products=500):
    users = [f"U{i}" for i in range(1, num_users + 1)]
    products = [f"P{i}" for i in range(1, num_products + 1)]
    store = UserProductStore()
    for u in users:
        interactions = random.sample(products, random.randint(5, 20))
        for p in interactions:
            store.add_interaction(u, p)
    return store, products


def performance_test(store, graph, engine, test_users=50):
    start = time.time()
    for _ in range(test_users):
        user = random.choice(list(store.user_data.keys()))
        engine.recommend(user)
    end = time.time()
    print(f"Performance test completed in {end - start:.4f} seconds for {test_users} recommendations")


# ==========================================================
# 5. MAIN DEMO
# ==========================================================

def run_demo():
    print("=== Optimized Recommendation System Phase 3 ===")

    # Initialize structures
    user_store = UserProductStore()
    product_graph = ProductGraph()

    # Sample interactions
    user_store.add_interaction("U1", "Laptop")
    user_store.add_interaction("U1", "Mouse")
    user_store.add_interaction("U1", "Keyboard")

    user_store.add_interaction("U2", "Laptop")
    user_store.add_interaction("U2", "Mouse")

    user_store.add_interaction("U3", "Keyboard")
    user_store.add_interaction("U3", "Monitor")

    # Build initial graph
    product_graph.build_from_user_data(user_store.user_data)

    # Recommendation engine
    engine = RecommendationEngine(user_store, product_graph)

    print("\n--- Recommendations for U2 ---")
    print(engine.recommend("U2"))

    print("\n--- Recommendations for New User U10 ---")
    print(engine.recommend("U10"))

    # Dynamic update (removal)
    old_products = user_store.get_user_products("U1").copy()
    user_store.remove_interaction("U1", "Mouse")
    new_products = user_store.get_user_products("U1").copy()
    product_graph.update_graph_incrementally("U1", old_products, new_products)

    print("\n--- Recommendations after update (U1) ---")
    print(engine.recommend("U1"))

    # Stress testing
    print("\n=== Stress Test with Large Dataset ===")
    large_store, products = generate_large_dataset(num_users=2000, num_products=1000)
    large_graph = ProductGraph()
    large_graph.build_from_user_data(large_store.user_data)
    large_engine = RecommendationEngine(large_store, large_graph)
    performance_test(large_store, large_graph, large_engine, test_users=100)


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":
    run_demo()
