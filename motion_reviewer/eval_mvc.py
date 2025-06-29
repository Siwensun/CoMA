import argparse
from utils.create_prompt import ask_gpt
import ast
import os
from tqdm import tqdm
SYS_PROMPT = (
    "You are an intelligent chatbot designed for evaluating the correctness of generative outputs for "
    "question-answer pairs. "
    "Your task is to compare the predicted answer with the correct answer and determine if they match "
    "meaningfully. Here’s how you can accomplish the task:\n"
    "——\n"
    "## INSTRUCTIONS:\n"
    "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
    "- Consider synonyms or paraphrases as valid matches.\n"
    "- Evaluate the correctness of the prediction compared to the answer."
)

USER_PROMPT = lambda pred, gt: (
    f"Please evaluate the following video-based question-answer pair:\n"
    "Question: What is the motion of the person rendered as a stick figure in the video?\n"
    f"Correct Answer: {gt}\n"
    f"Predicted Answer: {pred}\n"
    "Provide your evaluation only as a yes/no and score where the score is an integer value between 0 and 5, with 5 indicating the highest meaningful match.\n"
    "Please generate the response in the form of a Python dictionary string with keys 'pred' and 'score', where value of 'pred' is a string of 'yes' or 'no' and value of 'score' is in INTEGER, not STRING.\n"
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string.\n"
    "For example, your response should look like this: {{'pred': 'yes', 'score': 4.8}}"
)

def main(args):
    pred_path = args.pred_path
    gt_path = args.gt_path
    # read motion reviewr's answers
    print(f"Reading predictions from {pred_path}")
    print(f"Reading gt from {gt_path}")
    with open(pred_path,"r") as f:
        answers = [line.strip() for line in f.readlines()]
    # read gt prompts
    with open(gt_path,"r") as f:
        gt_prompts = [line.strip() for line in f.readlines()]

    eval_decisions = []
    eval_scores = []
    for pred, gt in tqdm(zip(answers, gt_prompts),desc="Evaluating", total=len(answers)):
        try:
            result = ask_gpt(sys_prompt=SYS_PROMPT,
                             user_prompt=USER_PROMPT(pred, gt),model='gpt-4.1-mini')
            result = result.choices[0].message.content
             # 清理 Markdown 和多余的大括号
            if result.startswith("```"):
                result = result.replace("```python", "").replace("```", "").strip()
        
            # 去除多余的外层花括号
            if result.startswith("{{") and result.endswith("}}"):
                result = result[1:-1]  # 去掉最外层一对大括号
            result = ast.literal_eval(result)
            eval_decisions.append(result['pred'])
            eval_scores.append(result['score'])
        except Exception as e:
            print(f"Result: {result}")
            print(f"Pred: {pred}")
            print(f"GT: {gt}")
            print(f"Skipped one pair due to error: {e}")
            continue

    acc = eval_decisions.count('yes') / len(eval_decisions)
    score_mean = sum(eval_scores)/ len(eval_scores)
    output_path = os.path.join(args.output_path,"experiment_results_4.1_min.log")
    with open(output_path,"w") as f:
        for pred,gt,dec, score in zip(answers, gt_prompts, eval_decisions, eval_scores):
            f.write(f"Prediction  : {pred}\n")
            f.write(f"Ground truth: {gt}\n")
            f.write(f"Decision    : {dec}\n")
            f.write(f"Score       : {score}\n\n")

        f.write(f"Final accuracy  : {acc}\n")
        f.write(f"Final mean score: {score_mean}")
    

    print(f"Accuracy = {acc} | Score mean = {score_mean}")
    print(f"Results saved to {output_path}")
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_path",type=str,help="Predictions text file path")
    parser.add_argument("--gt_path",type=str,help="GT text file path")
    parser.add_argument("--output_path",type=str,help="Output text file path")
    args = parser.parse_args()
    main(args)
