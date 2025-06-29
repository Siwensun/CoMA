import argparse
import json
import os
from utils import first_sequence_analyze, sequence_analyze_nobodypart, sequence_analyze_nobodypart_jsontool
from utils.llm_config import llm_sys_user
import re
import shutil
import time 

def temporal_complex(action):
    sys_prompt = """
    Your task is to determine whether a given motion description is sequential. A sequential description means that one action is completed before another begins. Note that the description may contain multiple actions, but if these actions occur simultaneously or without a clear temporal order, they are not considered sequential.
    If the motion description is sequential, return 1; otherwise, return 0.
Only return the number, do not include any other text.
    For example:
    1. ”Thierry Henry's classic celebration during the North London derby against Tottenham in November 2002 at Highbury.“ is 0.
    2. “What is a person's motion before making a penalty kick?” is 0.
    3. " An angry man sits on the court floor looking down, with the right arm to his chest and the left raised upwards to protest a verdict." is 0.
    4. “A person crawls forward on the floor, transitions to sitting, rises to standing, then with both arms extended forward performs two squats” is 1.
    5. "The Houston Astros manager walked to the field and then performed the Wakanda Forever gesture before the game started." is 1.
    6. "An away fan does the Mbappe celebration to taunt the home team, sits down, stands up and then starts kicking the air." is 1.
    """
    result = llm_sys_user(sys_prompt, action)
    result = int(re.search(r'\d+', result).group())
    return result

def main(texts_path, save_dir,group_dir):
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    if os.path.exists(group_dir):
        shutil.rmtree(group_dir)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(group_dir, exist_ok=True)
    actions = []
    template = """
    Analyze the given motion description and estimate the duration of the described motion. Your response should only include the estimated number of seconds required for the motion to be completed. All the motions I provide with you are no longer than 9s.
    For example:
    "a man walks slowly, raising his right arm proudly." is 4s.
    "a man stands up quickly and spins with arms extended upwards." is 5s
    "A man clasps his hands together, bows slightly, and then straightens up." is 6s
    """
    with open(texts_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            line = line.strip()
            if line:  
                actions.append(line)

    for count, action in enumerate(actions):
        start =time.time()
        type_action = temporal_complex(action)
        groupt_file_path = os.path.join(group_dir, f'{count}.txt')
        
        if type_action == 0:
            low_level_prompt = first_sequence_analyze(action)
            seconds = llm_sys_user(template,low_level_prompt)
            seconds = int(re.search(r'\d+', seconds).group())
            temp = {
                    'prompt': low_level_prompt,
                    'original prompt': action,
                    'motion length': seconds,
                    'action': action
                }
            
            json_file_path = os.path.join(save_dir, f'{count}_0.json')
            with open(json_file_path, "w", encoding='utf-8') as file:
                json.dump(temp, file, indent=4, ensure_ascii=False)
                print(f'Saved {count}_0.json')
                print(json.dumps(temp, indent=4, ensure_ascii=False))
            with open(groupt_file_path, "a") as file:
                file.write(f'{count}_0\n')
                
                
        elif type_action == 1:
            sequence_analyze_result = sequence_analyze_nobodypart(action)
            output = sequence_analyze_nobodypart_jsontool(action, sequence_analyze_result)
        
            for i, step in enumerate(output):
                low_level = first_sequence_analyze(step['prompt'])
                seconds = llm_sys_user(template,low_level)
                seconds = int(re.search(r'\d+', seconds).group())
                temp = {
                    'prompt': low_level,
                    'original prompt': step['prompt'],
                    'motion length': seconds,
                    'action': action
                }

                json_file_path = os.path.join(save_dir, f'{count}_{i}.json')
                with open(json_file_path, "w", encoding='utf-8') as file:
                    json.dump(temp, file, indent=4, ensure_ascii=False)
                    print(f'Saved {count}_{i}.json')
                    print(json.dumps(temp, indent=4, ensure_ascii=False))
                    
                
                with open(groupt_file_path, "a") as file:
                    file.write(f'{count}_{i}\n')
        else:
            raise ValueError("Invalid action type. Expected 0 or 1.")     
        end = time.time()
        print(f'Action {count} finished in {end-start} seconds')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process action sequences and save prompts.")
    parser.add_argument('--texts_path', type=str, required=True, help="Path to the text file containing action sequences.")
    parser.add_argument('--task_dir', type=str, required=True, help="Directory to save files.")

    args = parser.parse_args()
    save_dir = os.path.join(args.task_dir,'prompt')
    group_dir = os.path.join(args.task_dir,'group')
    main(args.texts_path,save_dir,group_dir)