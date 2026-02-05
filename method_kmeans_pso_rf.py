#!/usr/bin/env python3
"""
KMEANS+PSO+RF: K-Means + Particle Swarm Optimization + Random Forest
PROPOSED METHOD - Novel hybrid architecture combining PSO with RF-guided fitness.

This is a NEW CONTRIBUTION as literature review shows no existing implementation
of K-Means + PSO + RF for VRP optimization.

Key Features:
1. K-Means clustering for problem decomposition
2. PSO for route optimization (alternative to GA)
3. RF-guided hybrid fitness function
4. 2-opt + Or-opt local search
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_data
from utils.helpers import (calc_route_distance, calc_route_time, get_distance,
                          kmeans_clustering, train_rf_models, two_opt, or_opt,
                          nearest_neighbor_init)

# PSO Parameters
PSO_PARTICLES = 100
PSO_ITERATIONS = 200
PSO_W = 0.7          # Inertia weight
PSO_W_MIN = 0.4      # Minimum inertia (for adaptive)
PSO_W_MAX = 0.9      # Maximum inertia
PSO_C1 = 2.0         # Cognitive coefficient (personal best)
PSO_C2 = 2.0         # Social coefficient (global best)
PSO_V_MAX = 4.0      # Maximum velocity

# Hybrid Fitness Weights (same as KRG-VRP for fair comparison)
ALPHA = 0.40   # Distance component
BETA = 0.35    # RF-predicted cost  
GAMMA = 0.25   # RF-predicted time

def decode_position_to_route(position, n):
    """
    Decode continuous PSO position to discrete route using smallest position value (SPV)
    This is a key technique for applying PSO to permutation problems
    """
    indexed = [(position[i], i) for i in range(n)]
    indexed.sort()
    return [idx for _, idx in indexed]

def route_to_position(route, n, rng):
    """Convert route to continuous position for PSO"""
    position = np.zeros(n)
    for rank, idx in enumerate(route):
        position[idx] = rank + rng.random() * 0.5  # Add small noise
    return position

def run_kmeans_pso_rf(locations_df, warehouses_df, dist_matrix, time_matrix, vehicles_df, history_df, seed=42):
    """
    KMEANS + PSO + RF (PROPOSED - Novel Method)
    
    This is the FIRST implementation combining:
    - K-Means clustering for geographic decomposition
    - Particle Swarm Optimization for route optimization
    - Random Forest for cost/time prediction in fitness
    
    TRUE HYBRID ARCHITECTURE:
    - RF predictions contribute 60% to fitness (β+γ)
    - PSO particles guided by ML predictions
    
    NOVELTY:
    - PSO adapted for discrete VRP using Smallest Position Value (SPV)
    - RF-guided fitness enables ML-metaheuristic synergy
    - Adaptive inertia weight for better convergence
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
        
        # RF-GUIDED HYBRID FITNESS
        def hybrid_fitness(route_indices):
            route = decode(route_indices)
            dist, pred_cost, pred_time = predict_route_metrics(route)
            
            f_dist = 1.0 / (dist + 1e-6)
            f_cost = 1.0 / (pred_cost + 1e-6)
            f_time = 1.0 / (pred_time + 1e-6)
            
            return ALPHA * f_dist + BETA * f_cost + GAMMA * f_time
        
        # INITIALIZE PARTICLES
        particles_pos = []
        particles_vel = []
        
        # First particle: NN heuristic
        nn_route = nearest_neighbor_init(n, loc_ids, depot_id, dist_matrix)
        particles_pos.append(route_to_position(nn_route, n, rng))
        particles_vel.append(rng.uniform(-PSO_V_MAX/2, PSO_V_MAX/2, n))
        
        # Remaining particles: random
        while len(particles_pos) < PSO_PARTICLES:
            random_route = list(rng.permutation(n))
            particles_pos.append(route_to_position(random_route, n, rng))
            particles_vel.append(rng.uniform(-PSO_V_MAX/2, PSO_V_MAX/2, n))
        
        particles_pos = np.array(particles_pos)
        particles_vel = np.array(particles_vel)
        
        # Personal best positions and fitness
        pbest_pos = particles_pos.copy()
        pbest_fit = np.array([hybrid_fitness(decode_position_to_route(p, n)) for p in particles_pos])
        
        # Global best
        gbest_idx = np.argmax(pbest_fit)
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_fit = pbest_fit[gbest_idx]
        
        # PSO MAIN LOOP with adaptive inertia
        for iteration in range(PSO_ITERATIONS):
            # Adaptive inertia weight (decreases over iterations)
            w = PSO_W_MAX - (PSO_W_MAX - PSO_W_MIN) * (iteration / PSO_ITERATIONS)
            
            for i in range(PSO_PARTICLES):
                # Update velocity
                r1, r2 = rng.random(n), rng.random(n)
                
                cognitive = PSO_C1 * r1 * (pbest_pos[i] - particles_pos[i])
                social = PSO_C2 * r2 * (gbest_pos - particles_pos[i])
                
                particles_vel[i] = w * particles_vel[i] + cognitive + social
                
                # Clamp velocity
                particles_vel[i] = np.clip(particles_vel[i], -PSO_V_MAX, PSO_V_MAX)
                
                # Update position
                particles_pos[i] = particles_pos[i] + particles_vel[i]
                
                # Evaluate fitness
                route_indices = decode_position_to_route(particles_pos[i], n)
                current_fit = hybrid_fitness(route_indices)
                
                # Update personal best
                if current_fit > pbest_fit[i]:
                    pbest_fit[i] = current_fit
                    pbest_pos[i] = particles_pos[i].copy()
                    
                    # Update global best
                    if current_fit > gbest_fit:
                        gbest_fit = current_fit
                        gbest_pos = particles_pos[i].copy()
        
        # Get best route from global best position
        best_route_indices = decode_position_to_route(gbest_pos, n)
        route = decode(best_route_indices)
        
        # LOCAL SEARCH: 2-opt + Or-opt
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
        'method': 'KMEANS+PSO+RF',
        'pso_params': {
            'particles': PSO_PARTICLES,
            'iterations': PSO_ITERATIONS,
            'w_range': [PSO_W_MIN, PSO_W_MAX],
            'c1': PSO_C1,
            'c2': PSO_C2
        },
        'fitness_weights': {'alpha': ALPHA, 'beta': BETA, 'gamma': GAMMA}
    }

if __name__ == "__main__":
    from utils.data_loader import load_data
    import time
    
    data = load_data()
    start = time.time()
    result = run_kmeans_pso_rf(
        data['locations'], data['warehouses'], 
        data['dist_matrix'], data['time_matrix'],
        data['vehicles'], data['history'], seed=42
    )
    elapsed = time.time() - start
    
    print(f"\n{'='*50}")
    print("KMEANS+PSO+RF (PROPOSED - Novel) Results")
    print(f"{'='*50}")
    print(f"Distance: {result['distance_km']:.2f} km")
    print(f"Time: {result['time_min']:.2f} min")
    print(f"Cost: Rp {result['cost_rp']:,.0f}")
    print(f"Vehicles: {result['vehicles']}")
    print(f"Silhouette: {result['silhouette_score']:.4f}")
    print(f"Fitness Weights: α={ALPHA}, β={BETA}, γ={GAMMA}")
    print(f"Runtime: {elapsed:.2f}s")
