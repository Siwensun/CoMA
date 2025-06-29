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

def main(texts_dir, save_dir,group_dir):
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
    names = []
    for texts_path in os.listdir(texts_dir):
        
        texts_path = os.path.join(texts_dir, texts_path)
        with open(texts_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.strip()
                if line:  
                    actions.append(line)
                    names.append(texts_path.split('/')[-1].split('.')[0])

    for count, action in enumerate(actions):
        name = names[count]
        start =time.time()
        json_file_path = os.path.join(save_dir, f'{name}_0.json')
        groupt_file_path = os.path.join(group_dir, f'{name}.txt')
        if os.path.exists(json_file_path):
            print(f'{name}_0.json already exists, skipping...')
            continue
        
        low_level_prompt = first_sequence_analyze(action)
        #seconds = llm_sys_user(template,low_level_prompt)
        #seconds = int(re.search(r'\d+', seconds).group())
        temp = {
                'prompt': low_level_prompt,
                'original prompt': action,
                'action': action
            }
            
        
        with open(json_file_path, "w", encoding='utf-8') as file:
            json.dump(temp, file, indent=4, ensure_ascii=False)
            print(f'Saved {name}_0.json')
            print(json.dumps(temp, indent=4, ensure_ascii=False))
        with open(groupt_file_path, "a") as file:
            file.write(f'{name}_0\n')
        end = time.time()
        print(f'Action {name} finished in {end-start} seconds')
        
        
in_path = '/extra/xielab0/shanlins/CoMa/results/motion-fix/instruction'
out_path = '/extra/xielab0/shanlins/CoMa/results/motion-fix/prompt'
group_dir = '/extra/xielab0/shanlins/CoMa/results/motion-fix/group'

if __name__ == "__main__":
    main(in_path,out_path,group_dir)