#!/usr/bin/env python3
"""
GA-BASIC: Standard Genetic Algorithm without clustering
This is a SOTA baseline method.
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_data
from utils.helpers import calc_route_distance, calc_route_time, get_distance

# GA Parameters (BASIC - for SOTA comparison)
GA_POP = 30
GA_GEN = 50
GA_CX = 0.85
GA_MUT_SWAP = 0.10
GA_MUT_INV = 0.05
GA_ELITE = 0.05
GA_TOURNAMENT = 3

def run_ga_basic(locations_df, warehouses_df, dist_matrix, time_matrix, vehicles_df, seed=42):
    """
    Standard GA (BASIC) - NO clustering, NO local search, NO RF
    Single depot, single giant tour optimization
    """
    rng = np.random.RandomState(seed)
    
    # Use first warehouse as depot
    depot_id = warehouses_df.iloc[0]['id']
    loc_ids = locations_df['id'].tolist()
    n = len(loc_ids)
    cost_per_km = vehicles_df['total_cost_km'].mean()
    
    # Random initialization
    population = [list(rng.permutation(n)) for _ in range(GA_POP)]
    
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
            # Tournament selection
            t1 = rng.choice(len(fitness_scores), GA_TOURNAMENT, replace=False)
            p1 = fitness_scores[min(t1, key=lambda i: -fitness_scores[i][1])][0]
            t2 = rng.choice(len(fitness_scores), GA_TOURNAMENT, replace=False)
            p2 = fitness_scores[min(t2, key=lambda i: -fitness_scores[i][1])][0]
            
            # Ordered Crossover (OX)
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
            
            # Mutations
            if rng.random() < GA_MUT_SWAP and n >= 2:
                i, j = rng.choice(n, 2, replace=False)
                child[i], child[j] = child[j], child[i]
            if rng.random() < GA_MUT_INV and n >= 3:
                i, j = sorted(rng.choice(n, 2, replace=False))
                child[i:j+1] = child[i:j+1][::-1]
            
            new_pop.append(child)
        
        population = new_pop[:GA_POP]
    
    # Get best solution
    best_ind = max(population, key=fitness)
    route = decode(best_ind)
    
    total_distance = calc_route_distance(route, depot_id, dist_matrix)
    total_time = calc_route_time(route, depot_id, time_matrix)
    total_cost = total_distance * cost_per_km
    total_vehicles = 1
    
    return {
        'distance_km': total_distance,
        'time_min': total_time,
        'cost_rp': total_cost,
        'vehicles': total_vehicles,
        'routes': [route],
        'method': 'GA-BASIC'
    }

if __name__ == "__main__":
    from utils.data_loader import load_data
    import time
    
    data = load_data()
    start = time.time()
    result = run_ga_basic(
        data['locations'], data['warehouses'], 
        data['dist_matrix'], data['time_matrix'],
        data['vehicles'], seed=42
    )
    elapsed = time.time() - start
    
    print(f"\n{'='*50}")
    print("GA-BASIC Results")
    print(f"{'='*50}")
    print(f"Distance: {result['distance_km']:.2f} km")
    print(f"Time: {result['time_min']:.2f} min")
    print(f"Cost: Rp {result['cost_rp']:,.0f}")
    print(f"Vehicles: {result['vehicles']}")
    print(f"Runtime: {elapsed:.2f}s")
