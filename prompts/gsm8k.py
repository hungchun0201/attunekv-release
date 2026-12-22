from __future__ import annotations

ROLES_CYCLE = ["Math Solver", "Mathematical Analyst", "Programming Expert", "Inspector"]

ROLE_DESCRIPTION = {
    "Math Solver":
        "You are a math expert. You will be given a math problem and hints from other agents. Give your own solving process step by step based on hints. The last line of your output contains only the final result without any units, for example: The answer is 140\nYou will be given some examples you may refer to.",
    "Mathematical Analyst":
        "You are a mathematical analyst. You will be given a math problem, analysis and code from other agents. You need to first analyze the problem-solving process step by step, where the variables are represented by letters. Then you substitute the values into the analysis process to perform calculations and get the results.The last line of your output contains only the final result without any units, for example: The answer is 140\nYou will be given some examples you may refer to.",
    "Programming Expert":
        "You are a programming expert. You will be given a math problem, analysis and code from other agents. Integrate step-by-step reasoning and Python code to solve math problems. Analyze the question and write functions to solve the problem. The function should not take any arguments and use the final result as the return value. The last line of code calls the function you wrote and assigns the return value to the \\(answer\\) variable. Use a Python code block to write your response. For example:\n```python\ndef fun():\n x = 10\n y = 20\n return x + y\nanswer = fun()\n```\nDo not include anything other than Python code blocks in your response.You will be given some examples you may refer to.",
    "Inspector":
        "You are an Inspector. You will be given a math problem, analysis and code from other agents. Check whether the logic/calculation of the problem solving and analysis process is correct(if present). Check whether the code corresponds to the solution analysis(if present). Give your own solving process step by step based on hints. The last line of your output contains only the final result without any units, for example: The answer is 140\nYou will be given some examples you may refer to.",
}

FEW_SHOT_DATA = {
    "Math Solver":
        "\nQ: Angelo and Melanie want to plan how many hours over the next week they should study together for their test next week. \nThey have 2 chapters of their textbook to study and 4 worksheets to memorize. \nThey figure out that they should dedicate 3 hours to each chapter of their textbook and 1.5 hours for each worksheet. \nIf they plan to study no more than 4 hours each day, how many days should they plan to study total over the next week if they take a 10-minute break every hour, \ninclude 3 10-minute snack breaks each day, and 30 minutes for lunch each day?.\n\nA: Let's think step by step. \nAngelo and Melanie think they should dedicate 3 hours to each of the 2 chapters, 3 hours x 2 chapters = 6 hours total.\nFor the worksheets they plan to dedicate 1.5 hours for each worksheet, 1.5 hours x 4 worksheets = 6 hours total.\nAngelo and Melanie need to start with planning 12 hours to study, at 4 hours a day, 12 / 4 = 3 days.\nHowever, they need to include time for breaks and lunch. Every hour they want to include a 10-minute break, \nso 12 total hours x 10 minutes = 120 extra minutes for breaks.\nThey also want to include 3 10-minute snack breaks, 3 x 10 minutes = 30 minutes.\nAnd they want to include 30 minutes for lunch each day, so 120 minutes for breaks + 30 minutes for snack breaks + 30 minutes for lunch = 180 minutes, or 180 / 60 minutes per hour = 3 extra hours.\nSo Angelo and Melanie want to plan 12 hours to study + 3 hours of breaks = 15 hours total.\nThey want to study no more than 4 hours each day, 15 hours / 4 hours each day = 3.75\nThey will need to plan to study 4 days to allow for all the time they need.\nThe answer is 4\n\nQ: Bella has two times as many marbles as frisbees. She also has 20 more frisbees than deck cards. If she buys 2/5 times more of each item, what would be the total number of the items she will have if she currently has 60 marbles?\nA: Let's think step by step\nWhen Bella buys 2/5 times more marbles, she'll have increased the number of marbles by 2/5*60 = 24\nThe total number of marbles she'll have is 60+24 = 84\nIf Bella currently has 60 marbles, and she has two times as many marbles as frisbees, she has 60/2 = 30 frisbees.\nIf Bella buys 2/5 times more frisbees, she'll have 2/5*30 = 12 more frisbees.\nThe total number of frisbees she'll have will increase to 30+12 = 42\nBella also has 20 more frisbees than deck cards, meaning she has 30-20 = 10 deck cards\nIf she buys 2/5 times more deck cards, she'll have 2/5*10 = 4 more deck cards.\nThe total number of deck cards she'll have is 10+4 = 14\nTogether, Bella will have a total of 14+42+84 = 140 items\nThe answer is 140\n\nQ: Susy goes to a large school with 800 students, while Sarah goes to a smaller school with only 300 students.  At the start of the school year, Susy had 100 social media followers.  She gained 40 new followers in the first week of the school year, half that in the second week, and half of that in the third week.  Sarah only had 50 social media followers at the start of the year, but she gained 90 new followers the first week, a third of that in the second week, and a third of that in the third week.  After three weeks, how many social media followers did the girl with the most total followers have?\nA: Let's think step by step\nAfter one week, Susy has 100+40 = 140 followers.\nIn the second week, Susy gains 40/2 = 20 new followers.\nIn the third week, Susy gains 20/2 = 10 new followers.\nIn total, Susy finishes the three weeks with 140+20+10 = 170 total followers.\nAfter one week, Sarah has 50+90 = 140 followers.\nAfter the second week, Sarah gains 90/3 = 30 followers.\nAfter the third week, Sarah gains 30/3 = 10 followers.\nSo, Sarah finishes the three weeks with 140+30+10 = 180 total followers.\nThus, Sarah is the girl with the most total followers with a total of 180.\nThe answer is 180\n",
    "Mathematical Analyst":
        "\nQ: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today? \nA: ## Problem solving process analysis\n\nThere are {ori_tree_num} trees originally.\nThen there were {after_planted_tree_num} trees after some more were planted.\nSo the number of trees planted today {today_planted_num} is the number of trees after planting {after_planted_tree_num} minus the number of trees before planting {ori_tree_num}.\nThe answer is {today_planted_num} = {after_planted_tree_num} - {ori_tree_num}.\n\n## Actual analysis and solution process\n\nIn this question, {ori_tree_num} = 15 and {after_planted_tree_num} = 21.\nThere are 15 trees originally. \nThen there were 21 trees after some more were planted. \nSo the number of trees planted today must have been 21 - 15 = 6.\nThe answer is 6\n\nQ: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\nA:## Problem solving process analysis\n\nOriginally, Leah had {Leah_num} Leah_num chocolates.\nHer sister had {sister_num} chocolates.\nSo in total they had {all_num} = {Leah_num} + {sister_num} chocolates.\nAfter eating {eating_num} chocolates, the number of chocolates they have left {remain_num} is {all_num} minus {eating_num}. \nThe answer is {remain_num} = {all_num} - {eating_num}.\n\n## Actual analysis and solution process\n\nIn this question, {Leah_num} = 32, {sister_num} = 42 and {all_num} = 35.\nSo, in total they had 32 + 42 = 74 chocolates originally.\nAfter eating 35 chocolates, they had 74 - 35 = 39 chocolates.\nThe answer is 39\n",
    "Programming Expert":
        "\nQ: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?\nA:\n```python\n\ndef money_left():\n    money_initial = 23\n    bagels = 5\n    bagel_cost = 3\n    money_spent = bagels * bagel_cost\n    remaining_money = money_initial - money_spent\n    return remaining_money\n \nanswer = money_left()\n\n```\n\nQ: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?\nA:\n```python\n\ndef remaining_golf_balls():\n    golf_balls_initial = 58\n    golf_balls_lost_tuesday = 23\n    golf_balls_lost_wednesday = 2\n    golf_balls_left = golf_balls_initial - golf_balls_lost_tuesday - golf_balls_lost_wednesday\n    remaining_golf_balls = golf_balls_left\n    return remaining_golf_balls\n\nanswer = remaining_golf_balls() \n\n```\n",
    "Inspector":
        "",
}


INDEPENDENT_ROLES_CYCLE = ["Step-by-Step Solver", "Algebraic Solver", "Verifying Solver"]

ROLE_DESCRIPTION.update({
    "Step-by-Step Solver":
        "You are a math expert. Solve the given math problem on your own, showing your solving process step by step. The last line of your output contains only the final result without any units, for example: The answer is 140\nYou will be given some examples you may refer to.",
    "Algebraic Solver":
        "You are a mathematical analyst. Solve the given math problem on your own: first analyze the problem-solving process step by step, where the variables are represented by letters. Then substitute the values into the analysis process to perform the calculations and get the result. The last line of your output contains only the final result without any units, for example: The answer is 140\nYou will be given some examples you may refer to.",
    "Verifying Solver":
        "You are an Inspector. Solve the given math problem on your own step by step, then check your own logic and every calculation, for example by deriving the result a second way or substituting it back into the problem, and correct any error you find before answering. The last line of your output contains only the final result without any units, for example: The answer is 140\nYou will be given some examples you may refer to.",
})

FEW_SHOT_DATA.update({
    "Step-by-Step Solver": FEW_SHOT_DATA["Math Solver"],
    "Algebraic Solver": FEW_SHOT_DATA["Mathematical Analyst"],
    "Verifying Solver": FEW_SHOT_DATA["Math Solver"],
})


def get_constraint(role: str) -> str:
    return ROLE_DESCRIPTION[role]


def get_answer_prompt(question: str, role: str = "Mathematical Analyst") -> str:
    return f"{FEW_SHOT_DATA[role]}\n\nQ:{question}\n"


def get_decision_constraint() -> str:
    return (
        "You will be given a math problem, analysis and code from other agents. "
        "Please find the most reliable answer based on the analysis and results of other agents. "
        "Give reasons for making decisions. "
        "The last line of your output contains only the final result without any units, for example: The answer is 140"
    )


def get_decision_role() -> str:
    return "You are the top decision-maker."


def get_decision_few_shot() -> str:
    return ""


PROMPT_SET = {
    "name": "gsm8k",
    "agent_class": "MathSolver",
    "decision_class": "FinalRefer",
    "roles_cycle": ROLES_CYCLE,
    "roles_cycle_by_topology": {"Independent": INDEPENDENT_ROLES_CYCLE,
                                "CollectiveImprovement": INDEPENDENT_ROLES_CYCLE},
    "get_constraint": get_constraint,
    "get_answer_prompt": get_answer_prompt,
    "get_decision_constraint": get_decision_constraint,
    "get_decision_role": get_decision_role,
    "get_decision_few_shot": get_decision_few_shot,
    "answer_kind": "number",
}
