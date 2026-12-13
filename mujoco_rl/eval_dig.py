from eval_residual import evaluator, main

evaluate_cpu = evaluator("dig")

if __name__ == "__main__":
    main("dig", evaluate_cpu)
