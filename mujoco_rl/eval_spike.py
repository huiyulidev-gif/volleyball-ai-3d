from eval_residual import evaluator, main

evaluate_cpu = evaluator("spike")

if __name__ == "__main__":
    main("spike", evaluate_cpu)
