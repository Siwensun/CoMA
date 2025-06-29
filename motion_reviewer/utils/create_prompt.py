import os
from openai import OpenAI

def ask_gpt(sys_prompt,user_prompt,model='gpt-4.1-mini'):
    #print('ask_gpt')
    client = OpenAI()
    
    if sys_prompt is not None:
        messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": user_prompt
        }
        ]
    else:
        messages = [
        {
            "role": "user",
            "content": user_prompt
        }
        ]
    answer = client.chat.completions.create(
    model= model,
    messages=messages,
    )
    return answer
    
def ask_Qwen(sys_prompt,user_prompt):
    print('ask_Qwen')
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    client = OpenAI(base_url=base_url)
    answer = client.chat.completions.create(
        model= 'qwen2.5-72b-instruct',
        temperature=0.7,
        top_p=0.8,
        max_tokens=512,
        extra_body={
        "repetition_penalty": 1.05,
        },
        messages=[
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )
    return answer

def ask_deepseek(user_prompt):
    print('ask_deepseek')
    base_url="https://api.deepseek.com"
    client = OpenAI(base_url=base_url)
    answer = client.chat.completions.create(
        model= 'deepseek-reasoner',
        max_tokens=1024,
        temperature=0.6,
        stream=False,
        messages=[
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )
    return answer
def get_prompt_ds_1(sentence):
    template = """
Task Description:

Your task is to generate motion descriptions for different body parts based on a given Motion Description. The body parts include:
	•	Right arm
	•	Left arm
	•	Right leg
	•	Left leg

Instructions:
	1.	Extract motion information: Identify the motion described in the input and break it down into movements for each body part.
 
	2.	If the Motion Description does not explicitly mention certain body parts, output their motion description 'None'. 
 
	3.	Maintain rationality: Ensure that each body part’s motion is appropriate and consistent with human biomechanics.
 
	4.	Use a unified subject: Each motion description should start with “a man” to maintain consistency.
 
	5.	If the motion involves the head or spine (bow, look right, look left), describe it under both Right arm and Left arm. (e.g. example1)
 
	6. If the description involves both hands or both legs performing the same action (for example: walking, play the guitar, play the violin, turn, run, jog, sit, applause, play golf, jump, hop), the corresponding Right arm & Left arm or Right leg & Left leg descriptions should be identical. (e.g. example2)

Input Format:

Motion Description: [Insert motion description here]

Output Format:

Right arm: [Right arm motion description.]  
Left arm: [Left arm motion description.]  
Right leg: [Right leg motion description.]  
Left leg: [Left leg motion description.]  

Example 1:

Input:

Motion Description: A man kicks low with his left foot while moving his head away.

Output:

Right arm: a man moves his head away.  
Left arm: a man moves his head away.  
Right leg: None  
Left leg: a man kicks low with his left foot.  

Example 2:

Input:

Motion Description: A man slowly walks backwards while playing the guitar.

Output:

Right arm: a man plays the guitar.  
Left arm: a man plays the guitar.  
Right leg: a man slowly walks backwards.  
Left leg: a man slowly walks backwards.   

Example3:

Input:

Motion Description: A man bows while turning his body left on his foot.  

Output:
Right arm: a man bows.  
Left arm: a man bows.  
Right leg: a man turns his body left on his foot.  
Left leg: a man turns his body left on his foot. 

Example3

Input3:
a person throws something with their left arm.

Output3:
Right arm: None.  
Left arm: a man throws something with their left arm.  
Right leg: None.  
Left leg: None.   

Now, the input is shown below. You have to give the output in the same format as shown in the example.
"""
    text_prompt = 'Motion Description: {}'.format(sentence)
    prompt = template + '\n'+text_prompt
    return prompt

def get_prompt_ds_2(sentence1,sentence2):
    template = """
    You are given two motion descriptions, each stored as a dictionary with the following keys:
	•	'motion': describes the overall movement of a person.
	•	'Right arm', 'Left arm', 'Right leg', 'Left leg': describe movements of individual body parts.

Your task is to compare the 'motion' values of two dictionaries:
	•	Motion Description 1: the standard motion
	•	Motion Description 2: the observed motion
 
    Objective:
	1.	Determine if the two 'motion' values describe approximately the same overall movement.
	2.	If they do not match, generate motion instructions for any mismatched body parts so that Motion Description 2 can match Motion Description 1.
 
    Approximate Match Definition:=
    Two motions are approximately the same if they describe the same type of action (e.g., walking, raising an arm, jumping), even if the details (like speed, height, or duration) differ.

    Example:
	•	Motion 1: “A man walks in a circle while raising his left arm.”
	•	Motion 2: “A person walks clockwise and raises their left arm.”
    These are approximately the same.

    Guidelines for Handling Body Parts:

Use the following rules for each body part (Left arm, Right arm, Left leg, Right leg):
	•	If both Motion1 and Motion2 have value None → Output: None
	•	If Motion1 is None, but Motion2 has a value → Output: motion in Motion1
	•	If Motion1 has a value, but Motion2 is None → Output: body part motion from Motion1
	•	If both have values → Only compare if the body part motion is not approximately same. If they are same, output 'None'. If not, output  body part motion from Motion1
 
    How to Handle Mismatches:
	•	For Left/Right arm mismatches → Use the corresponding arm description in Motion1.
	•	For Lower body mismatches → Use both Left leg and Right leg descriptions in Motion1 to form a cohesive and natural lower body motion.
    
    Output Instructions:
	•	Always start from 'motion' in Motion Description 1.
	•	If the overall motion is approximately the same → Output 'None' for all body parts.
	•	If not, for each mismatched body part, output a correction instruction, using “a man” as the subject.
    •	Do not explain the mismatch. Just give the corrected motion.
    
    Input Format:
    Motion Description1: [Insert text here]
    Motion Description2: [Insert text here]

    Output Format:
    Left arm: [Insert motion or “None”]
    Right arm: [Insert motion or “None”]
    Lower body: [Insert motion or “None”]
    
    
    Example1
    Input:
    Motion Description1: {
        "Right arm": "a man picks up something with the right hand.",
        "Left arm": "a man waves with the left hand.",
        "Right leg": None,
        "Left leg": None,
        "motion": "A man picks up something with the right hand while waving with the left hand."
    }
    Motion Description2: {
        "Right arm": None,
        "Left arm": "a man throws something with his left arm.",
        "Right leg": None,
        "Left leg": None,
        "motion": "a person throws something with their left arm."
    }
    
    Output:
    Left arm: a man waves with the left hand.
    Right arm: a man picks up something with the right hand.
 Lower body: None
 
    Example2
    Input:
    Motion Description1: {
        "Right arm": None,
        "Left arm": "a man raises his left arm.",
        "Right leg": "a man kicks high with his right leg.",
        "Left leg": None,
        "motion": "A man kicks high with right leg while raising left arm."
    }
    Motion Description2: {
        "Right arm": None,
        "Left arm": None,
        "Right leg": "a man kicks with his right foot.",
        "Left leg": None,
        "motion": "a person kicks with their right foot"
    }
    
    Output:
    Left arm: a man raises his left arm.
    Right arm: None
 Lower body: None
 
    Example3
    Input:
    Motion Description1: {
        "Right arm": "a man dodges a hit to his head.",
        "Left arm": "a man dodges a hit to his head.",
        "Right leg": "None",
        "Left leg": "a man performs a low kick with the left foot.",
        "motion": "A man performs a low kick with the left foot while dodging a hit to his head."
    }
    Motion Description2: {
        "Right arm": "None.",
        "Left arm": "a man raises his left hand to his head.",
        "Right leg": "None.",
        "Left leg": "None.",
        "motion": "a person raises their left hand to their head."
    
    Output:
    Left arm: a man dodges a hit to his head.
    Right arm: a man dodges a hit to his head.
 Lower body: a man performs a low kick with the left foot.
 
    Example4:
    Input:
    Motion Description1:  {
        "Right arm": "None.",
        "Left arm": "None.",
        "Right leg": "a man takes three slow steps forward and then jumps, landing softly.",
        "Left leg": "a man takes three slow steps forward and then jumps, landing softly.",
        "motion": "The man takes three slow steps forward and then jumps, landing softly."
    },
    Motion Description2: {
        "Right arm": "a man stretches with his right arm out straight, lowers it, then raises it again.",
        "Left arm": "a man stretches his left arm out straight, lowers it, then raises it again.",
        "Right leg": "None.",
        "Left leg": "None.",
        "motion": "a person stands with their arms out straight, lowers them, then raises them again"
    },
    Output:
    Left arm: The man takes three slow steps forward and then jumps, landing softly.
    Right arm: The man takes three slow steps forward and then jumps, landing softly.
 Lower body: a man takes three slow steps forward and then jumps, landing softly
 
    Now, the input is shown below. You have to give the output in the same format as shown in the example.
    """
    ask = f"""
    Motion Description1:{sentence1}
    Motion Description2:{sentence2}
    """
    prompt = template + '\n'+ask
    return prompt

def get_sys_prompt1():
    sys_prompt = """
Task Description:

Your task is to generate motion descriptions for different body parts based on a given Motion Description. The body parts include:
	•	Right arm
	•	Left arm
	•	Right leg
	•	Left leg

Instructions:
	1.	Extract motion information: Identify the motion described in the input and break it down into movements for each body part.
 
	2.	If the Motion Description does not explicitly mention certain body parts, output their motion description 'None'. 
 
	3.	Maintain rationality: Ensure that each body part’s motion is appropriate and consistent with human biomechanics.
 
	4.	Use a unified subject: Each motion description should start with “a man” to maintain consistency.
 
	5.	If the motion involves the head or spine (bow, look right, look left), describe it under both Right arm and Left arm. (e.g. example1)
 
	6. If the description involves both hands or both legs performing the same action (for example: walking, play the guitar, play the violin, turn, run, jog, sit, applause, play golf, jump, hop, walk with both legs bent), the corresponding Right arm & Left arm or Right leg & Left leg descriptions should be identical. (e.g. example2)

Input Format:

Motion Description: [Insert motion description here]

Output Format:

Right arm: [Right arm motion description.]  
Left arm: [Left arm motion description.]  
Right leg: [Right leg motion description.]  
Left leg: [Left leg motion description.]  

Example 1:

Input:

Motion Description: A man kicks low with his left foot while moving his head away.

Output:

Right arm: a man moves his head away.  
Left arm: a man moves his head away.  
Right leg: None  
Left leg: a man kicks low with his left foot.  

Example 2:

Input:

Motion Description: A man slowly walks backwards while playing the guitar.

Output:

Right arm: a man plays the guitar.  
Left arm: a man plays the guitar.  
Right leg: a man slowly walks backwards.  
Left leg: a man slowly walks backwards.   

Example3:

Input:

Motion Description: A man bows while turning his body left on his foot.  

Output:
Right arm: a man bows.  
Left arm: a man bows.  
Right leg: a man turns his body left on his foot.  
Left leg: a man turns his body left on his foot. 

Example3

Input3:
a person throws something with their left arm.

Output3:
Right arm: None.  
Left arm: a man throws something with their left arm.  
Right leg: None.  
Left leg: None.   


Example4

Input4:
a man walks sideways with both legs bent

Output4:
Right arm: None.  
Left arm: None.  
Right leg: a man walks sideways with both legs bent.  
Left leg: a man walks sideways with both legs bent. 

Example4

Input4:
a man walks sideways with both arms raised

Output4:
Right arm: a man raises his both arms.  
Left arm: a man raises his both arms.  
Right leg: a man walks sideways.  
Left leg: a man walks sideways.
"""
    return sys_prompt

def get_sys_prompt2():
    sys_prompt =  """
    You are given two motion descriptions, each stored as a dictionary with the following keys:
	•	'motion': describes the overall movement of a person.
	•	'Right arm', 'Left arm', 'Right leg', 'Left leg': describe movements of individual body parts.

Your task is to compare the 'motion' values of two dictionaries:
	•	Motion Description 1: the standard motion
	•	Motion Description 2: the observed motion
 
    Objective:
	1.	Determine if the two 'motion' values describe approximately the same overall movement.
	2.	If they do not match, generate motion instructions for any mismatched body parts so that Motion Description 2 can match Motion Description 1.
 
    Approximate Match Definition:=
    Two motions are approximately the same if they describe the same type of action (e.g., walking, raising an arm, jumping), even if the details (like speed, height, or duration) differ. If the two 'motion' values are approximately the same, there is no mismatch in the body parts. Otherwise, there is a mismatch in the body parts. This guideline is very important for you to judge whether two motions are approximately same. Pleas pay attention to this guideline.

    Example:
	•	Motion 1: “A man walks in a circle while raising his left arm.”
	•	Motion 2: “A person walks clockwise and raises their left arm.”
 
    These are approximately the same.

    Guidelines for Handling Body Parts:

Use the following rules for each body part (Left arm, Right arm, Left leg, Right leg):
	•	If both Motion1 and Motion2 have value None → Output: None
	•	If Motion1 is None, but Motion2 has a value → Output: motion in Motion1
	•	If Motion1 has a value, but Motion2 is None → Output: body part motion from Motion1
	•	If both have values → Only compare if the body part motion is not approximately matched. If they are matched, output 'None'. If not, output  body part motion from Motion1
 
    How to Handle Mismatches:
	•	For Left/Right arm mismatches → Use the corresponding arm description in Motion1.
	•	For Lower body mismatches → Use both Left leg and Right leg descriptions in Motion1 to form a cohesive and natural lower body motion.
    
    Output Instructions:
	•	Always start from 'motion' in Motion Description 1.
	•	If the overall motion is approximately the same → Output 'None' for all body parts.
	•	If not, for each mismatched body part, output a correction instruction, using “a man” as the subject.
    •	Do not explain the mismatch. Just give the corrected motion.
    
    Input Format:
    Motion Description1: [Insert text here]
    Motion Description2: [Insert text here]

    Output Format:
    Left arm: [Insert motion or “None”]
    Right arm: [Insert motion or “None”]
    Lower body: [Insert motion or “None”]
    
    
    Example1
    Input:
    Motion Description1: {
        "Right arm": "a man picks up something with the right hand.",
        "Left arm": "a man waves with the left hand.",
        "Right leg": None,
        "Left leg": None,
        "motion": "A man picks up something with the right hand while waving with the left hand."
    }
    Motion Description2: {
        "Right arm": None,
        "Left arm": "a man throws something with his left arm.",
        "Right leg": None,
        "Left leg": None,
        "motion": "a person throws something with their left arm."
    }
    
    Output:
    Left arm: a man waves with the left hand.
    Right arm: a man picks up something with the right hand.
 Lower body: None
 
    Example2
    Input:
    Motion Description1: {
        "Right arm": None,
        "Left arm": "a man raises his left arm.",
        "Right leg": "a man kicks high with his right leg.",
        "Left leg": None,
        "motion": "A man kicks high with right leg while raising left arm."
    }
    Motion Description2: {
        "Right arm": None,
        "Left arm": None,
        "Right leg": "a man kicks with his right foot.",
        "Left leg": None,
        "motion": "a person kicks with their right foot"
    }
    
    Output:
    Left arm: a man raises his left arm.
    Right arm: None
 Lower body: None
 
    Example3
    Input:
    Motion Description1: {
        "Right arm": "a man dodges a hit to his head.",
        "Left arm": "a man dodges a hit to his head.",
        "Right leg": "None",
        "Left leg": "a man performs a low kick with the left foot.",
        "motion": "A man performs a low kick with the left foot while dodging a hit to his head."
    }
    Motion Description2: {
        "Right arm": "None.",
        "Left arm": "a man raises his left hand to his head.",
        "Right leg": "None.",
        "Left leg": "None.",
        "motion": "a person raises their left hand to their head."
    
    Output:
    Left arm: a man dodges a hit to his head.
    Right arm: a man dodges a hit to his head.
 Lower body: a man performs a low kick with the left foot.
 
    Example4:
    Input:
    Motion Description1:  {
        "Right arm": "None.",
        "Left arm": "None.",
        "Right leg": "a man takes three slow steps forward and then jumps, landing softly.",
        "Left leg": "a man takes three slow steps forward and then jumps, landing softly.",
        "motion": "The man takes three slow steps forward and then jumps, landing softly."
    },
    Motion Description2: {
        "Right arm": "a man stands with his right arm out straight, lowers it, then raises it again.",
        "Left arm": "a man stands with his left arm out straight, lowers it, then raises it again.",
        "Right leg": "None.",
        "Left leg": "None.",
        "motion": "a person stands with their arms out straight, lowers them, then raises them again"
    },
    Output:
    Left arm: The man takes three slow steps forward and then jumps, landing softly.
    Right arm: The man takes three slow steps forward and then jumps, landing softly.
 Lower body: a man takes three slow steps forward and then jumps, landing softly
    """
    return sys_prompt