from eval_residual import evaluator, main

evaluate_cpu = evaluator("tip")

if __name__ == "__main__":
    main("tip", evaluate_cpu)
