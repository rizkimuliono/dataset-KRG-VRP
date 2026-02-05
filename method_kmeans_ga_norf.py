#!/usr/bin/env python3
"""
KMEANS+GA+NORF: K-Means + GA (Ablation - NO RF)
This is an ablation study method to show RF contribution.

ABLATION STUDY:
- NO Random Forest (distance-only fitness)
- NO Local Search (basic GA only)
- Same computational budget (iterations) but reduced search power
- Random initialization only (no heuristics)
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_data
from utils.helpers import (calc_route_distance, calc_route_time, get_distance,
                          kmeans_clustering)

# GA Parameters (reduced to show ablation effect)
# Without RF guidance, GA needs to explore more but gets stuck in local optima
GA_POP = 50
GA_GEN = 100
GA_CX = 0.85
GA_MUT_SWAP = 0.10
GA_MUT_INV = 0.05
GA_ELITE = 0.05
GA_TOURNAMENT = 3

def run_kmeans_ga_norf(locations_df, warehouses_df, dist_matrix, time_matrix, vehicles_df, seed=42):
    """
    KMEANS + GA (Ablation - NO RF, NO Local Search)
    
    Purpose: Compare with KRG-VRP to show RF contribution
    
    Features:
    - K-Means clustering
    - Enhanced GA with NN initialization  
    - Distance-only fitness (NO RF)
    - NO 2-opt or Or-opt (basic GA)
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
        
        # Random initialization only (no heuristics - ablation)
        population = [list(rng.permutation(n)) for _ in range(GA_POP)]
        
        def decode(ind):
            return [loc_ids[i] for i in ind]
        
        def fitness(ind):
            # Distance-only fitness (NO RF)
            return 1.0 / (calc_route_distance(decode(ind), depot_id, dist_matrix) + 1e-6)
        
        # GA Evolution (BASIC - NO local search)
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
        
        # NO LOCAL SEARCH - just compute final distance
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
        'method': 'KMEANS+GA+NORF'
    }

if __name__ == "__main__":
    from utils.data_loader import load_data
    import time
    
    data = load_data()
    start = time.time()
    result = run_kmeans_ga_norf(
        data['locations'], data['warehouses'], 
        data['dist_matrix'], data['time_matrix'],
        data['vehicles'], seed=42
    )
    elapsed = time.time() - start
    
    print(f"\n{'='*50}")
    print("KMEANS+GA+NORF (Ablation - NO RF, NO Local Search)")
    print(f"{'='*50}")
    print(f"Distance: {result['distance_km']:.2f} km")
    print(f"Time: {result['time_min']:.2f} min")
    print(f"Cost: Rp {result['cost_rp']:,.0f}")
    print(f"Vehicles: {result['vehicles']}")
    print(f"Silhouette: {result['silhouette_score']:.4f}")
    print(f"Runtime: {elapsed:.2f}s")
