#!/usr/bin/env python3
"""
GA+SOLOMON: Genetic Algorithm with Solomon Insertion Heuristic
This is a SOTA baseline method that uses Solomon's I1 insertion heuristic
for better initial population.
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_data
from utils.helpers import (calc_route_distance, calc_route_time, get_distance,
                          kmeans_clustering)

# GA Parameters (BASIC - for SOTA comparison)
GA_POP = 30
GA_GEN = 50
GA_CX = 0.85
GA_MUT_SWAP = 0.10
GA_MUT_INV = 0.05
GA_ELITE = 0.05
GA_TOURNAMENT = 3

def solomon_insertion(n, loc_ids, depot_id, dist_matrix):
    """
    Solomon I1 Insertion Heuristic
    Start with farthest customer, then iteratively insert with minimum cost
    """
    if n == 0:
        return []
    if n == 1:
        return [0]
    
    remaining = set(range(n))
    farthest_idx = max(remaining, key=lambda x: get_distance(dist_matrix, depot_id, loc_ids[x]))
    route = [farthest_idx]
    remaining.remove(farthest_idx)
    
    while remaining:
        best_idx, best_pos, best_cost = None, 0, float('inf')
        for idx in remaining:
            for pos in range(len(route) + 1):
                if pos == 0:
                    prev = depot_id
                else:
                    prev = loc_ids[route[pos-1]]
                next_node = depot_id if pos == len(route) else loc_ids[route[pos]]
                
                cost = (get_distance(dist_matrix, prev, loc_ids[idx]) +
                       get_distance(dist_matrix, loc_ids[idx], next_node) -
                       get_distance(dist_matrix, prev, next_node))
                
                if cost < best_cost:
                    best_cost, best_idx, best_pos = cost, idx, pos
        
        if best_idx is not None:
            route.insert(best_pos, best_idx)
            remaining.remove(best_idx)
    
    return route

def run_ga_solomon(locations_df, warehouses_df, dist_matrix, time_matrix, vehicles_df, seed=42):
    """
    GA + Solomon Insertion (SOTA Baseline)
    - K-Means clustering
    - Solomon I1 heuristic for initialization
    - Standard GA optimization
    - NO local search, NO RF fitness
    """
    rng = np.random.RandomState(seed)
    clusters, cluster_to_wh, sil_score = kmeans_clustering(locations_df, warehouses_df, seed)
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
        
        # Solomon insertion for first individual
        solomon_route = solomon_insertion(n, loc_ids, depot_id, dist_matrix)
        
        # Initialize population with Solomon + random
        population = [solomon_route]
        while len(population) < GA_POP:
            population.append(list(rng.permutation(n)))
        
        def decode(ind):
            return [loc_ids[i] for i in ind]
        
        def fitness(ind):
            return 1.0 / (calc_route_distance(decode(ind), depot_id, dist_matrix) + 1e-6)
        
        # GA Evolution
        for gen in range(GA_GEN):
            fitness_scores = [(ind, fitness(ind)) for ind in population]
            fitness_scores.sort(key=lambda x: x[1], reverse=True)
            
            elite_count = max(1, int(GA_POP * GA_ELITE))
            new_pop = [ind.copy() for ind, _ in fitness_scores[:elite_count]]
            
            while len(new_pop) < GA_POP:
                t1 = rng.choice(len(fitness_scores), GA_TOURNAMENT, replace=False)
                p1 = fitness_scores[min(t1, key=lambda i: -fitness_scores[i][1])][0]
                t2 = rng.choice(len(fitness_scores), GA_TOURNAMENT, replace=False)
                p2 = fitness_scores[min(t2, key=lambda i: -fitness_scores[i][1])][0]
                
                if rng.random() < GA_CX and n >= 2:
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
                
                if rng.random() < GA_MUT_SWAP and n >= 2:
                    i, j = rng.choice(n, 2, replace=False)
                    child[i], child[j] = child[j], child[i]
                if rng.random() < GA_MUT_INV and n >= 3:
                    i, j = sorted(rng.choice(n, 2, replace=False))
                    child[i:j+1] = child[i:j+1][::-1]
                
                new_pop.append(child)
            
            population = new_pop[:GA_POP]
        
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
        'method': 'GA+SOLOMON'
    }

if __name__ == "__main__":
    from utils.data_loader import load_data
    import time
    
    data = load_data()
    start = time.time()
    result = run_ga_solomon(
        data['locations'], data['warehouses'], 
        data['dist_matrix'], data['time_matrix'],
        data['vehicles'], seed=42
    )
    elapsed = time.time() - start
    
    print(f"\n{'='*50}")
    print("GA+SOLOMON Results")
    print(f"{'='*50}")
    print(f"Distance: {result['distance_km']:.2f} km")
    print(f"Time: {result['time_min']:.2f} min")
    print(f"Cost: Rp {result['cost_rp']:,.0f}")
    print(f"Vehicles: {result['vehicles']}")
    print(f"Silhouette: {result['silhouette_score']:.4f}")
    print(f"Runtime: {elapsed:.2f}s")
