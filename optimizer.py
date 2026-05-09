# optimizer.py

def run_optimization(start_x=0.0, learning_rate=0.1, max_iters=100, tolerance=1e-6):
    """
    Task 2: Gradient Descent Optimizer
    Objective Function: f(x) = x^2 - 6x + 9
    Analytical Derivative (Gradient): f'(x) = 2x - 6
    """
    current_x = start_x

    for i in range(max_iters):
        # 1. Gradient Calculation
        gradient = 2 * current_x - 6

        # 2. Gradient Update Execution
        # Update x by stepping towards the local minimum based on the learning rate
        next_x = current_x - learning_rate * gradient

        # 3. Convergence Logic & Early Stopping
        # Check if the change between iterations is within the precision threshold (tolerance)
        if abs(next_x - current_x) < tolerance:
            current_x = next_x
            print(f"Algorithm converged at iteration {i + 1}.")
            break

        current_x = next_x

    # Calculate the final minimum cost achieved
    final_cost = current_x ** 2 - 6 * current_x + 9

    # Return the optimized x, minimum cost, and total iterations
    return current_x, final_cost, i + 1


if __name__ == "__main__":
    # Execute the optimizer with default parameters
    best_x, min_cost, total_iters = run_optimization()

    print(f"--- Task 2 Optimization Results ---")
    print(f"Optimized x: {best_x:.4f}")
    print(f"Minimum Cost: {min_cost:.4f}")
    print(f"Total Iterations: {total_iters}")