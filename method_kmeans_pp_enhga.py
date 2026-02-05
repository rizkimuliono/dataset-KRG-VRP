#!/usr/bin/env python3
"""
KMEANS++ENHGA: K-Means++ Enhanced Genetic Algorithm
SOTA baseline method from literature.

Reference:
- K-Means++ initialization: Arthur & Vassilvitskii (2007)
- Enhanced GA operators for VRP

This is a STANDARD SOTA implementation:
- NO local search
- NO RF fitness
- Basic GA parameters
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_data
from utils.helpers import (calc_route_distance, calc_route_time, get_distance)

# GA Parameters (BASIC - for SOTA comparison)
GA_POP = 30
GA_GEN = 50
GA_CX = 0.85
GA_MUT_SWAP = 0.10
GA_MUT_INV = 0.05
GA_ELITE = 0.05
GA_TOURNAMENT = 3


def kmeans_plus_plus_clustering(locations_df, warehouses_df, seed=42):
    """
    K-Means++ Clustering with improved centroid initialization.
    
    K-Means++ uses weighted probability based on squared distance
    to select initial centroids, leading to better convergence.
    
    Reference: Arthur, D., & Vassilvitskii, S. (2007).
    "k-means++: The advantages of careful seeding"
    """
    rng = np.random.RandomState(seed)
    n_clusters = len(warehouses_df)
    coords = locations_df[['latitude', 'longitude']].values
    n_samples = len(coords)
    
    # K-Means++ initialization
    centroids = []
    
    # Step 1: Choose first centroid randomly
    first_idx = rng.choice(n_samples)
    centroids.append(coords[first_idx])
    
    # Step 2: Choose remaining centroids with probability proportional to D^2
    for _ in range(1, n_clusters):
        # Compute distances to nearest centroid
        distances = np.zeros(n_samples)
        for i in range(n_samples):
            min_dist = float('inf')
            for c in centroids:
                d = np.sqrt((coords[i][0] - c[0])**2 + (coords[i][1] - c[1])**2)
                min_dist = min(min_dist, d)
            distances[i] = min_dist ** 2  # Squared distance
        
        # Normalize to get probabilities
        prob = distances / (distances.sum() + 1e-10)
        
        # Choose next centroid
        next_idx = rng.choice(n_samples, p=prob)
        centroids.append(coords[next_idx])
    
    centroids = np.array(centroids)
    
    # Run K-Means iterations with K-Means++ initial centroids
    MAX_ITER = 100
    labels = np.zeros(n_samples, dtype=int)
    
    for _ in range(MAX_ITER):
        # Assignment step
        old_labels = labels.copy()
        for i in range(n_samples):
            min_dist = float('inf')
            for j, c in enumerate(centroids):
                d = np.sqrt((coords[i][0] - c[0])**2 + (coords[i][1] - c[1])**2)
                if d < min_dist:
                    min_dist = d
                    labels[i] = j
        
        # Check convergence
        if np.array_equal(labels, old_labels):
            break
        
        # Update step
        for j in range(n_clusters):
            cluster_points = coords[labels == j]
            if len(cluster_points) > 0:
                centroids[j] = cluster_points.mean(axis=0)
    
    # Assign clusters to nearest warehouses
    cluster_to_wh = {}
    for cluster_id in range(n_clusters):
        centroid = centroids[cluster_id]
        best_wh = None
        best_dist = float('inf')
        for _, wh in warehouses_df.iterrows():
            d = np.sqrt((centroid[0] - wh['latitude'])**2 + (centroid[1] - wh['longitude'])**2)
            if d < best_dist:
                best_dist = d
                best_wh = wh['id']
        cluster_to_wh[cluster_id] = best_wh
    
    # Build cluster data
    clusters = {i: [] for i in range(n_clusters)}
    for idx, row in locations_df.iterrows():
        cluster_id = labels[idx]
        clusters[cluster_id].append({
            'id': row['id'],
            'lat': row['latitude'],
            'lon': row['longitude'],
            'demand_kg': row['demand_kg']
        })
    
    # Silhouette score
    from sklearn.metrics import silhouette_score
    sil_score = silhouette_score(coords, labels) if n_clusters > 1 else 0
    
    return clusters, cluster_to_wh, sil_score


def enhanced_ga_operators(population, n, rng, ga_cx, ga_mut_swap, ga_mut_inv, fitness_func, ga_elite, ga_tournament):
    """
    Enhanced GA operators with improved selection and mutation.
    """
    fitness_scores = [(ind, fitness_func(ind)) for ind in population]
    fitness_scores.sort(key=lambda x: x[1], reverse=True)
    
    pop_size = len(population)
    elite_count = max(1, int(pop_size * ga_elite))
    new_pop = [ind.copy() for ind, _ in fitness_scores[:elite_count]]
    
    while len(new_pop) < pop_size:
        # Tournament selection
        t1 = rng.choice(len(fitness_scores), ga_tournament, replace=False)
        p1 = fitness_scores[min(t1, key=lambda i: -fitness_scores[i][1])][0]
        t2 = rng.choice(len(fitness_scores), ga_tournament, replace=False)
        p2 = fitness_scores[min(t2, key=lambda i: -fitness_scores[i][1])][0]
        
        # Ordered Crossover (OX)
        if rng.random() < ga_cx and n >= 2:
            start, end = sorted(rng.choice(n, 2, replace=False))
            child = [-1] * n
            child[start:end] = p1[start:end]
            remaining = [g for g in p2 if g not in child[start:end]]
            idx = 0
            for i in range(n):
                if child[i] == -1:
                    child[i] = remaining[idx]
                    idx += 1
        else:
            child = p1.copy()
        
        # Swap mutation
        if rng.random() < ga_mut_swap and n >= 2:
            i, j = rng.choice(n, 2, replace=False)
            child[i], child[j] = child[j], child[i]
        
        # Inversion mutation
        if rng.random() < ga_mut_inv and n >= 3:
            i, j = sorted(rng.choice(n, 2, replace=False))
            child[i:j+1] = child[i:j+1][::-1]
        
        new_pop.append(child)
    
    return new_pop[:pop_size]


def run_kmeans_pp_enhga(locations_df, warehouses_df, dist_matrix, time_matrix, vehicles_df, seed=42):
    """
    K-Means++ Enhanced GA (SOTA Baseline)
    
    Features:
    - K-Means++ clustering (better initialization than standard K-Means)
    - Standard GA with OX crossover and mutations
    - NO local search (basic implementation)
    - NO RF fitness (distance-only)
    
    This represents a well-known SOTA approach from literature.
    """
    rng = np.random.RandomState(seed)
    clusters, cluster_to_wh, sil_score = kmeans_plus_plus_clustering(locations_df, warehouses_df, seed)
    cost_per_km = vehicles_df['total_cost_km'].mean()
    
    total_distance = 0
    total_time = 0
    total_cost = 0
    total_vehicles = 0
    all_routes = []
    
    for cluster_id, locations in clusters.items():
        if not locations:
            continue
        
        depot_id = cluster_to_wh.get(cluster_id)
        loc_ids = [loc['id'] for loc in locations]
        n = len(loc_ids)
        
        if n == 1:
            route = loc_ids
            dist = calc_route_distance(route, depot_id, dist_matrix)
            time_val = calc_route_time(route, depot_id, time_matrix)
            total_distance += dist
            total_time += time_val
            total_cost += dist * cost_per_km
            total_vehicles += 1
            all_routes.append({'depot': depot_id, 'route': route})
            continue
        
        # Random initialization
        population = [list(rng.permutation(n)) for _ in range(GA_POP)]
        
        def decode(ind):
            return [loc_ids[i] for i in ind]
        
        def fitness(ind):
            return 1.0 / (calc_route_distance(decode(ind), depot_id, dist_matrix) + 1e-6)
        
        # GA Evolution (BASIC - NO local search)
        for gen in range(GA_GEN):
            population = enhanced_ga_operators(
                population, n, rng, GA_CX, GA_MUT_SWAP, GA_MUT_INV,
                fitness, GA_ELITE, GA_TOURNAMENT
            )
        
        # Get best solution (NO local search applied)
        best_ind = max(population, key=fitness)
        route = decode(best_ind)
        
        dist = calc_route_distance(route, depot_id, dist_matrix)
        time_val = calc_route_time(route, depot_id, time_matrix)
        
        total_distance += dist
        total_time += time_val
        total_cost += dist * cost_per_km
        total_vehicles += 1
        all_routes.append({'depot': depot_id, 'route': route})
    
    return {
        'distance_km': total_distance,
        'time_min': total_time,
        'cost_rp': total_cost,
        'vehicles': total_vehicles,
        'routes': all_routes,
        'silhouette_score': sil_score,
        'method': 'KMEANS++ENHGA'
    }


if __name__ == "__main__":
    from utils.data_loader import load_data
    import time
    
    data = load_data()
    start = time.time()
    result = run_kmeans_pp_enhga(
        data['locations'], data['warehouses'], 
        data['dist_matrix'], data['time_matrix'],
        data['vehicles'], seed=42
    )
    elapsed = time.time() - start
    
    print(f"\n{'='*50}")
    print("KMEANS++ENHGA (SOTA) Results")
    print(f"{'='*50}")
    print(f"Distance: {result['distance_km']:.2f} km")
    print(f"Time: {result['time_min']:.2f} min")
    print(f"Cost: Rp {result['cost_rp']:,.0f}")
    print(f"Vehicles: {result['vehicles']}")
    print(f"Silhouette: {result['silhouette_score']:.4f}")
    print(f"Runtime: {elapsed:.2f}s")
