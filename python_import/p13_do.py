import p11_car
import p12_tv

print("======================")
print("p13_do.py의 module 이름은 :", __name__)
print("======================")

# 아까처럼 실행하면, 이번엔 조금 다르게 나온다. __name__를 각 파일에 적어뒀는데, 그 파일 이름이 적혀 나온다. 

# 운전하다
# p11_car.py의 modeule 이름은 :  p11_car
# 시청하다
# p12_tv.py의 modele 이름은 : p12_tv
# ======================
# p13_do.py의 module 이름은 : __main__

p11_car.drive()
p12_tv.watch()
