# this code is for testing the product constraint penalty term H function used in LDPC Ising model generation
# the original H function from the paper actually is not that effective
# the improved H function makes sure that when it's minimized, the constrains is always satisfied

def constraint_satisfied(sigma_pm : int, sigma_pm_prev : int, sigma_im : int) -> bool:
    return sigma_pm == (sigma_pm_prev * sigma_im)


def h_function_original(sigma_pm: int, sigma_pm_prev: int, sigma_im: int, sigma_am: int) -> float:
    tangle_term = 0.5 * (sigma_im * sigma_pm + sigma_im * sigma_pm_prev + sigma_pm * sigma_pm_prev)
    helper_term = (0.5 + sigma_am) * (2 * sigma_am - sigma_im - sigma_pm - sigma_pm_prev)
    return (tangle_term + helper_term)


def h_function_improved(sigma_pm: int, sigma_pm_prev: int, sigma_im: int, sigma_am: int) -> float:
    tangle_term = - sigma_pm + (2 - sigma_pm) * (sigma_pm_prev + sigma_im) + 2 * sigma_pm_prev * sigma_im
    helper_term = sigma_am * (2 * sigma_pm - 4 * sigma_pm_prev - 4 * sigma_im - 4)
    constant_term = 7
    return (tangle_term + helper_term + constant_term)


def get_truth_table(obj_func) -> dict[tuple[int, int, int, int], (float, bool)]:
    truth_table = {}
    for sigma_im in [1, -1]:
        for sigma_pm_prev in [1, -1]:
            for sigma_pm in [1, -1]:
                for sigma_am in [1, -1]:
                    val = obj_func(sigma_pm, sigma_pm_prev, sigma_im, sigma_am)
                    truth_table[(sigma_im, sigma_pm_prev, sigma_pm, sigma_am)] = (val, constraint_satisfied(sigma_pm, sigma_pm_prev, sigma_im))
    return truth_table


def main():
    truth_table = get_truth_table(h_function_original)
    # truth_table = get_truth_table(h_function_improved)
    print("sigma_im\tsigma_pm_prev\tsigma_pm\tsigma_am\t(H_val, constraint_satisfied)")
    # Sort by increasing H_val (the first element of the value tuple)
    for key, value in sorted(truth_table.items(), key=lambda kv: kv[1][0]):
        sigma_im, sigma_pm_prev, sigma_pm, sigma_am = key
        print(f"{sigma_im}\t{sigma_pm_prev}\t{sigma_pm}\t{sigma_am}\t\t{value}")


if __name__ == "__main__":
    main()