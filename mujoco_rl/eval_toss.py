from eval_residual import evaluator, main

evaluate_cpu = evaluator("toss")

if __name__ == "__main__":
    main("toss", evaluate_cpu)
