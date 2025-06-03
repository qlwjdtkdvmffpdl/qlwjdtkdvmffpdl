from machine.car import drive #프롬을 사용할 때는 함수명까지 
from machine.tv import watch

drive()
watch()

print("++++++++++++++++++++++++++++")
# from machine import car
# from machine import tv 이 두개도 된다.
from machine import car, tv

car.drive()
tv.watch()