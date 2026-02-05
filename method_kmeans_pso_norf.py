#!/usr/bin/env python3
"""
KMEANS+PSO+NORF: K-Means + PSO (Ablation - NO RF)
This is an ablation study method to show RF contribution in PSO-based approach.

ABLATION STUDY:
- NO Random Forest (distance-only fitness)
- NO Local Search (basic PSO only)
- Reduced parameters to show ablation effect
- Random initialization only (no heuristics)
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_data
from utils.helpers import (calc_route_distance, calc_route_time, get_distance,
                          kmeans_clustering)

# PSO Parameters (reduced for ablation - no RF guidance)
PSO_PARTICLES = 50
PSO_ITERATIONS = 100
PSO_W_MIN = 0.4
PSO_W_MAX = 0.9
PSO_C1 = 2.0
PSO_C2 = 2.0
PSO_V_MAX = 4.0

def decode_position_to_route(position, n):
    """Decode continuous PSO position to discrete route using SPV"""
    indexed = [(position[i], i) for i in range(n)]
    indexed.sort()
    return [idx for _, idx in indexed]

def route_to_position(route, n, rng):
    """Convert route to continuous position for PSO"""
    position = np.zeros(n)
    for rank, idx in enumerate(route):
        position[idx] = rank + rng.random() * 0.5
    return position

def run_kmeans_pso_norf(locations_df, warehouses_df, dist_matrix, time_matrix, vehicles_df, seed=42):
    """
    KMEANS + PSO (Ablation - NO RF, NO Local Search)
    
    Purpose: Compare with KMEANS+PSO+RF to show RF contribution
    
    Features:
    - K-Means clustering
    - PSO optimization with SPV encoding
    - Distance-only fitness (NO RF)
    - NO 2-opt or Or-opt (basic PSO)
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
        
        def decode(ind):
            return [loc_ids[i] for i in ind]
        
        # DISTANCE-ONLY FITNESS (NO RF)
        def fitness(route_indices):
            route = decode(route_indices)
            dist = calc_route_distance(route, depot_id, dist_matrix)
            return 1.0 / (dist + 1e-6)
        
        # Initialize particles
        particles_pos = []
        particles_vel = []
        
        # Random initialization only (no heuristics - ablation)
        while len(particles_pos) < PSO_PARTICLES:
            random_route = list(rng.permutation(n))
            particles_pos.append(route_to_position(random_route, n, rng))
            particles_vel.append(rng.uniform(-PSO_V_MAX/2, PSO_V_MAX/2, n))
        
        particles_pos = np.array(particles_pos)
        particles_vel = np.array(particles_vel)
        
        # Personal best
        pbest_pos = particles_pos.copy()
        pbest_fit = np.array([fitness(decode_position_to_route(p, n)) for p in particles_pos])
        
        # Global best
        gbest_idx = np.argmax(pbest_fit)
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_fit = pbest_fit[gbest_idx]
        
        # PSO main loop (BASIC - NO local search)
        for iteration in range(PSO_ITERATIONS):
            w = PSO_W_MAX - (PSO_W_MAX - PSO_W_MIN) * (iteration / PSO_ITERATIONS)
            
            for i in range(PSO_PARTICLES):
                r1, r2 = rng.random(n), rng.random(n)
                
                cognitive = PSO_C1 * r1 * (pbest_pos[i] - particles_pos[i])
                social = PSO_C2 * r2 * (gbest_pos - particles_pos[i])
                
                particles_vel[i] = w * particles_vel[i] + cognitive + social
                particles_vel[i] = np.clip(particles_vel[i], -PSO_V_MAX, PSO_V_MAX)
                
                particles_pos[i] = particles_pos[i] + particles_vel[i]
                
                route_indices = decode_position_to_route(particles_pos[i], n)
                current_fit = fitness(route_indices)
                
                if current_fit > pbest_fit[i]:
                    pbest_fit[i] = current_fit
                    pbest_pos[i] = particles_pos[i].copy()
                    
                    if current_fit > gbest_fit:
                        gbest_fit = current_fit
                        gbest_pos = particles_pos[i].copy()
        
        # Best route
        best_route_indices = decode_position_to_route(gbest_pos, n)
        route = decode(best_route_indices)
        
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
        'method': 'KMEANS+PSO+NORF'
    }

if __name__ == "__main__":
    from utils.data_loader import load_data
    import time
    
    data = load_data()
    start = time.time()
    result = run_kmeans_pso_norf(
        data['locations'], data['warehouses'], 
        data['dist_matrix'], data['time_matrix'],
        data['vehicles'], seed=42
    )
    elapsed = time.time() - start
    
    print(f"\n{'='*50}")
    print("KMEANS+PSO+NORF (Ablation - NO RF, NO Local Search)")
    print(f"{'='*50}")
    print(f"Distance: {result['distance_km']:.2f} km")
    print(f"Time: {result['time_min']:.2f} min")
    print(f"Cost: Rp {result['cost_rp']:,.0f}")
    print(f"Vehicles: {result['vehicles']}")
    print(f"Silhouette: {result['silhouette_score']:.4f}")
    print(f"Runtime: {elapsed:.2f}s")
