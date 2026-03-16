from gpt2_topk import topk_for_prompt

if __name__ == "__main__":
    

    # Top probabilities:
    #
    # '\n' 0.3384275734424591
    # ' The' 0.05249890685081482
    #' It' 0.040741708129644394
    #
    # Explanation: Probably model was trained on text where the question was followed by a 
    # newline and then the answer, so it predicts '\n' as the most likely next token. 
    # The next most likely tokens are ' The' and ' It', which could be the start of a sentence 
    # answering the question.

    print('\n---\n')

    prompt = "The capital of France is a city called"
    top10 = topk_for_prompt(prompt)

    print("Prompt:", prompt)
    for token, prob in top10:
        print(repr(token), prob)

    # Top probabilities:
    #
    # ' Paris' 0.07120456546545029
    # ' Marse' 0.052792154252529144
    # ' Mont' 0.02862256020307541