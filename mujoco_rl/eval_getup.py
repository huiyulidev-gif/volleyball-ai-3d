from eval_residual import evaluator, main

evaluate_cpu = evaluator("getup")

if __name__ == "__main__":
    main("getup", evaluate_cpu)
