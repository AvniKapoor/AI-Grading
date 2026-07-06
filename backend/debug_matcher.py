from app.grading.matcher import match_answer_blocks

ocr_text = """
1)
Photosynthesis is the process by which green plants make their own food using sunlight, water and carbon dioxide.

2)
Physical changes are changes that affect the size, shape or state of a substance but no new substance is formed.

3)
Respiration is the process by which our body takes in oxygen and releases energy.

4)
The water cycle is the continuous movement of water on Earth.

5)
Given, mass of metal block = 500 g
Density = Mass / Volume
Density = 500 / 100 = 5 g/cm³
"""

questions = [
    SimpleNamespace(id=34, number="1", text="Define photosynthesis. Write the word equation for photosynthesis and explain why it is important for plants.", order_index=1),
    SimpleNamespace(id=35, number="2", text="Differentiate between physical changes and chemical changes. Give two examples of each.", order_index=2),
    SimpleNamespace(id=36, number="3", text="Explain the process of respiration in humans. Name the main organs involved in the respiratory system.", order_index=3),
    SimpleNamespace(id=37, number="4", text="Describe the water cycle with the help of the stages: evaporation, condensation, precipitation, and collection.", order_index=4),
    SimpleNamespace(id=38, number="5", text="A metal block has a mass of 500 g and a volume of 100 cm³. Calculate its density and state the formula used.", order_index=5),
]

pages = [{"page": 1, "text": ocr_text}]

result = match_answer_blocks(pages, questions)

for q in questions:
    r = result[q.id]
    print("\nQUESTION", q.number)
    print("confidence:", r.get("confidence"))
    print("match_tier:", r.get("match_tier"))
    print("reason:", r.get("mapping_reason"))
    print("pages:", r.get("page_numbers"))
    print("answer:", r.get("answer_text")) source "/Users/chronosphere/Desktop/AI Grade/backend/.venv/bin/activate"

