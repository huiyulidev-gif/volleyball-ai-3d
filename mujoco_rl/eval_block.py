from eval_residual import evaluator, main

evaluate_cpu = evaluator("block")

if __name__ == "__main__":
    main("block", evaluate_cpu)
