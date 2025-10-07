from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

VALID_ROLES = {"system", "user", "assistant"}

def validate_messages(msgs):
    for i, m in enumerate(msgs):
        if "role" not in m:
            raise ValueError(f"messages[{i}]에 'role' 키가 없습니다. 현재 키들: {list(m.keys())}")
        if m["role"] not in VALID_ROLES:
            raise ValueError(f"messages[{i}].role 값이 잘못되었습니다: {m['role']} (허용: {VALID_ROLES})")
        if "content" not in m:
            raise ValueError(f"messages[{i}]에 'content' 키가 없습니다.")

def get_ai_response(messages):
    # 요청 전 메시지 검증
    validate_messages(messages)
    res = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.9,
        messages=messages,
    )
    return res.choices[0].message.content

messages = [
    {"role": "system", "content": "너는 나를 서포트 하는 AI다"}
]

while True:
    user_input = input("나 : ")
    if user_input.strip().lower() == "exit":
        break

    # 사용자 메시지 추가
    messages.append({"role": "user", "content": user_input})

    try:
        ai_response = get_ai_response(messages)
    except Exception as e:
        # 디버깅을 돕기 위해 현재 messages를 출력
        print("\n[디버깅] 현재 messages 상태:")
        for i, m in enumerate(messages):
            print(i, m)
        print("\n에러:", e)
        break

    # 어시스턴트 메시지 추가 (키 정확히!)
    messages.append({"role": "assistant", "content": ai_response})

    print("AI:", ai_response)
