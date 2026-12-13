from eval_residual import evaluator, main

evaluate_cpu = evaluator("jump_serve")

if __name__ == "__main__":
    main("jump_serve", evaluate_cpu)
