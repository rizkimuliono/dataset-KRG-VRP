#!/usr/bin/env python3
"""
KRG-VRP: K-Means + Random Forest + Genetic Algorithm
PROPOSED METHOD with true hybrid architecture.

Key Features:
1. K-Means clustering for problem decomposition
2. RF-guided hybrid fitness (α=0.40, β=0.35, γ=0.25)
3. Multiple smart initializations (NN, FI, Sweep, CI)
4. Adaptive mutation with stagnation detection
5. 2-opt + Or-opt local search cascade
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_data
from utils.helpers import (calc_route_distance, calc_route_time, get_distance,
                          kmeans_clustering, train_rf_models, two_opt, or_opt,
                          nearest_neighbor_init, farthest_insertion_init,
                          cheapest_insertion_init, sweep_init)

# Enhanced GA Parameters
GA_POP = 100
GA_GEN = 200
GA_CX = 0.85
GA_ELITE = 0.05
GA_TOURNAMENT = 3

# Hybrid Fitness Weights (KEY NOVELTY)
ALPHA = 0.40  # Distance component
BETA = 0.35   # RF-predicted cost
GAMMA = 0.25  # RF-predicted time

def run_krg_vrp(locations_df, warehouses_df, dist_matrix, time_matrix, vehicles_df, history_df, seed=42):
    """
    KRG-VRP: K-Means + Random Forest + Genetic Algorithm (PROPOSED)
    
    TRUE HYBRID ARCHITECTURE:
    - RF predictions contribute 60% to fitness (β+γ)
    - ML actively guides metaheuristic search
    
    ENHANCEMENTS:
    1. RF-guided hybrid fitness function
    2. Multiple smart initialization strategies
    3. Adaptive mutation based on stagnation
    4. 2-opt + Or-opt local search cascade
    """
    rng = np.random.RandomState(seed)
    clusters, cluster_to_wh, sil_score = kmeans_clustering(locations_df, warehouses_df, seed)
    cost_per_km = vehicles_df['total_cost_km'].mean()
    
    # Train RF models
    rf_cost, rf_time = train_rf_models(history_df)
    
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
        
        # Get depot coordinates for sweep
        depot_data = warehouses_df[warehouses_df['id'] == depot_id]
        depot_lat = depot_data['latitude'].values[0] if len(depot_data) > 0 else 0
        depot_lon = depot_data['longitude'].values[0] if len(depot_data) > 0 else 0
        
        # MULTIPLE INITIALIZATION STRATEGIES
        population = []
        
        # Strategy 1: Nearest Neighbor
        nn_route = nearest_neighbor_init(n, loc_ids, depot_id, dist_matrix)
        population.append(nn_route)
        
        # Strategy 2: Farthest Insertion
        fi_route = farthest_insertion_init(n, loc_ids, depot_id, dist_matrix)
        population.append(fi_route)
        
        # Strategy 3: Sweep Algorithm
        sweep_route = sweep_init(n, locations, depot_lat, depot_lon)
        if sweep_route:
            population.append(sweep_route)
        
        # Strategy 4: Cheapest Insertion
        if n >= 3:
            ci_route = cheapest_insertion_init(n, loc_ids, depot_id, dist_matrix)
            population.append(ci_route)
        
        # Fill with random solutions
        while len(population) < GA_POP:
            population.append(list(rng.permutation(n)))
        
        def decode(ind):
            return [loc_ids[i] for i in ind]
        
        def predict_route_metrics(route):
            dist = calc_route_distance(route, depot_id, dist_matrix)
            time_val = calc_route_time(route, depot_id, time_matrix)
            total_demand = sum(loc['demand_kg'] for loc in locations)
            
            feature = np.array([[dist, time_val, total_demand]])
            pred_cost = rf_cost.predict(feature)[0]
            pred_time = rf_time.predict(feature)[0]
            return dist, pred_cost, pred_time
        
        # RF-GUIDED HYBRID FITNESS (KEY NOVELTY)
        def hybrid_fitness(ind):
            route = decode(ind)
            dist, pred_cost, pred_time = predict_route_metrics(route)
            
            f_dist = 1.0 / (dist + 1e-6)
            f_cost = 1.0 / (pred_cost + 1e-6)
            f_time = 1.0 / (pred_time + 1e-6)
            
            # Hybrid fitness: F = α·f_dist + β·f_cost + γ·f_time
            return ALPHA * f_dist + BETA * f_cost + GAMMA * f_time
        
        # Track stagnation for adaptive mutation
        best_fitness_history = []
        stagnation_counter = 0
        
        # GA Evolution with adaptive mutation
        for gen in range(GA_GEN):
            fitness_scores = [(ind, hybrid_fitness(ind)) for ind in population]
            fitness_scores.sort(key=lambda x: x[1], reverse=True)
            
            best_fitness_history.append(fitness_scores[0][1])
            
            # Detect stagnation
            if len(best_fitness_history) >= 10:
                if best_fitness_history[-1] <= best_fitness_history[-10] * 1.001:
                    stagnation_counter += 1
                else:
                    stagnation_counter = 0
            
            # Adaptive mutation rates
            adaptive_mut_swap = 0.10 + min(0.15, stagnation_counter * 0.02)
            adaptive_mut_inv = 0.05 + min(0.10, stagnation_counter * 0.01)
            
            elite_count = max(1, int(GA_POP * GA_ELITE))
            new_pop = [ind.copy() for ind, _ in fitness_scores[:elite_count]]
            
            # Inject random solutions if heavily stagnated
            if stagnation_counter >= 15 and gen < GA_GEN - 20:
                num_random = max(2, int(GA_POP * 0.15))
                for _ in range(num_random):
                    new_pop.append(list(rng.permutation(n)))
                stagnation_counter = 0
            
            while len(new_pop) < GA_POP:
                # Tournament selection
                t1 = rng.choice(len(fitness_scores), GA_TOURNAMENT, replace=False)
                p1 = fitness_scores[min(t1, key=lambda i: -fitness_scores[i][1])][0]
                t2 = rng.choice(len(fitness_scores), GA_TOURNAMENT, replace=False)
                p2 = fitness_scores[min(t2, key=lambda i: -fitness_scores[i][1])][0]
                
                # Ordered Crossover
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
                
                # Adaptive mutations
                if rng.random() < adaptive_mut_swap and n >= 2:
                    i, j = rng.choice(n, 2, replace=False)
                    child[i], child[j] = child[j], child[i]
                if rng.random() < adaptive_mut_inv and n >= 3:
                    i, j = sorted(rng.choice(n, 2, replace=False))
                    child[i:j+1] = child[i:j+1][::-1]
                # Scramble mutation for diversity
                if rng.random() < 0.03 and n >= 4:
                    start, end = sorted(rng.choice(n, 2, replace=False))
                    segment = child[start:end+1]
                    rng.shuffle(segment)
                    child[start:end+1] = list(segment)
                
                new_pop.append(child)
            
            population = new_pop[:GA_POP]
        
        # Select best by distance (after RF-guided evolution)
        def dist_fitness(ind):
            return calc_route_distance(decode(ind), depot_id, dist_matrix)
        
        best_ind = min(population, key=dist_fitness)
        route = decode(best_ind)
        
        # LOCAL SEARCH CASCADE: 2-opt + Or-opt
        route, _ = two_opt(route, depot_id, dist_matrix)
        route, dist = or_opt(route, depot_id, dist_matrix)
        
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
        'method': 'KRG-VRP',
        'fitness_weights': {'alpha': ALPHA, 'beta': BETA, 'gamma': GAMMA}
    }

if __name__ == "__main__":
    from utils.data_loader import load_data
    import time
    
    data = load_data()
    start = time.time()
    result = run_krg_vrp(
        data['locations'], data['warehouses'], 
        data['dist_matrix'], data['time_matrix'],
        data['vehicles'], data['history'], seed=42
    )
    elapsed = time.time() - start
    
    print(f"\n{'='*50}")
    print("KRG-VRP (PROPOSED) Results")
    print(f"{'='*50}")
    print(f"Distance: {result['distance_km']:.2f} km")
    print(f"Time: {result['time_min']:.2f} min")
    print(f"Cost: Rp {result['cost_rp']:,.0f}")
    print(f"Vehicles: {result['vehicles']}")
    print(f"Silhouette: {result['silhouette_score']:.4f}")
    print(f"Fitness Weights: α={ALPHA}, β={BETA}, γ={GAMMA}")
    print(f"Runtime: {elapsed:.2f}s")
