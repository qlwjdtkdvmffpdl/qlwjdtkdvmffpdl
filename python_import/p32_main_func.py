import p31_sample

x = 222

def main_func():
    print("x :", x)
    
main_func()
# x : 222
#위의 코드를 보면, 임포트를 하고, 완전히 똑같은 구조를 가졌지만 다른 값을 가진 함수가 있는데, 이 때 이걸 실행하면 그냥 이 파일의 코드가 먼저 실행된다.

p31_sample.test()
# x : 111
