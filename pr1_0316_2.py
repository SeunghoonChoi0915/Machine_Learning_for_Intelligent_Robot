import numpy as np 
import matplotlib.pyplot as plt

vel = float(input("초기 속도를 입력하세요: "))
ang = float(input("초기 각도를 입력하세요: "))
height = float(input("초기 높이를 입력하세요: "))

theta = np.deg2rad(ang)

g = 9.81

"""
최대 높이: h = h0 + v0^2sintheta^2 / 2g
땅에 떨어지는 시간: t = (v0sin + 루트((v0sin)^2+2gh0)) / g
날라간 거리 : R = v0cos * t
포물선 방정식: y = h0 + xtantheta - (gx^2/(2v0^2cos^2theta))
"""

hmax = height + (vel**2 * (np.sin(theta))**2) / (2 * g)

# 땅에 떨어지는 시간
time = (vel * np.sin(theta) + np.sqrt((vel * np.sin(theta))**2 + 2 * g * height)) / g

# 날아간 거리
R = vel * np.cos(theta) * time

print(f"최고점 높이: {hmax:.1f} m")
print(f"날아간 거리: {R:.1f} m")

# 궤적 그래프
t = np.linspace(0, time, 100)
x = vel * np.cos(theta) * t
y = height + vel * np.sin(theta) * t - 0.5 * g * t**2

plt.plot(x, y)
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Projectile Motion")
plt.grid(True)
plt.show()


g = 9.81
class dynamics:
    
    def __init__(self, vel, ang, height):
        self.vel = vel
        self.ang = ang
        self.height = height
        self.theta = np.deg2rad(ang)
        self.time_e = 0

    def max_height(self):
        hmax = self.height + (self.vel**2 * (np.sin(self.theta))**2) / (2 * g)
        print(f"최고점 높이: {hmax:.1f} m")
        return hmax
    
    def time_e(self):
        # 땅에 떨어지는 시간
        time_e = (self.vel * np.sin(self.theta) + np.sqrt((self.vel * np.sin(self.theta))**2 + 2 * g * self.height)) / g
        self.time_e = time_e
        return self.time_e
    def far(self):
        R = self.vel * np.cos(self.theta) * self.time_e
        print(f"날아간 거리: {R:.1f} m")
        return R
        
def main():
    vel = float(input("초기 속도를 입력하세요: "))
    ang = float(input("초기 각도를 입력하세요: "))
    height = float(input("초기 높이를 입력하세요: "))
    dynamic = dynamics(vel, ang, height)
    hmax = dynamic.max_height()
    time_e = dynamic.time_e
    far_e = dynamic.far()
    
if __name__ == "__main__":
    main()