import numpy as np
import matplotlib.pyplot as plt
import random as r

# Baseline NN: 4-neuron single-hidden-layer 
# fully connected network with tanh activation, 
# trained by MSE on x(t) and v(t) over t∈[0,2π].

# input t
t = np.linspace(0, 2*np.pi, 100)

# хотим написать нейронную сеть для моделирования физического нелинейного(!) процесса. 
# Потом сравним ее с сетью, куда будет заложен физический закон

# t -> сеть -> (x, y)

def tanh(f):
    return (np.e**(2*f) - 1) / (np.e**(2*f) + 1)

# 1 слой - пусть 4 нейрона
# w1, w2, w3, w4 <-> b1, b2, b3, b4
# выход - x : wx, bx / v : wv, bv

x = np.cos(t)
v = -np.sin(t)

# МОИ НЕЙРОНЫ
w0, b0 = np.random.uniform(-2, 2, 4), np.random.uniform(-2, 2, 4) # w_j и b_j, 4 ур-я
wx, bx = np.random.uniform(-2, 2, 4), r.uniform(-4, 4) # w_x и b_x
wv, bv = np.random.uniform(-2, 2, 4), r.uniform(-4, 4) # w_v и b_v

# получим систему из 4 уравнений, выход (x_cap) - сумма этих уравнений

# grad = 2/len(t) * np.mean(tanh(w0[0]*t+b0[0]) * (x_cap-np.cos(t)))
# относительно параметра wx_1, только по ОДНОМУ ВЕСУ, как обучающий пример
# Далее будет полноценный вектор-градиент из 4 частных производных

# Теперь алгоритм обратного распространения ошибки, после написания полной потери.
# Loss_total = L = Lx + Lv

# dL/dw0_1 = dL_x/dw0_1 + dL_v/dw0_1, где
# dL_x/dw0_1 = dL_x/dx_cap * dx_cap/dw0_1, также со скоростью
# dL_v/dw0_1 = dL_v/dv_cap * dv_cap/dw0_1

# Хотим сделать градиент по всем wx, тогда как есть формула для одного
# -> получить массив из градиентов, то есть вычислить каждый wx_j , и зааапендить

eta = 0.01 # шаг обучения, чтобы не перескакивать минимум

Loss_log = []
x_cap = np.sum(wx[j] * tanh(w0[j]*t + b0[j]) for j in range(4)) + bx
v_cap = np.sum(wv[j] * tanh(w0[j]*t + b0[j]) for j in range(4)) + bv
Loss = 1/len(t) * np.sum(((x_cap - x)**2 + (v_cap - v)**2))
Loss_log.append((0, Loss))

for epoch in range(15_000): # качество предсказания повышается с количеством итераций
    x_cap = np.sum(wx[j] * tanh(w0[j]*t + b0[j]) for j in range(4)) + bx #!!!
    v_cap = np.sum(wv[j] * tanh(w0[j]*t + b0[j]) for j in range(4)) + bv #!!!

    Loss = 1/len(t) * np.sum(((x_cap - x)**2 + (v_cap - v)**2)) # MSE
        
    delta_x = 2/len(t) * (x_cap - x)
    delta_v = 2/len(t) * (v_cap - v)

    grad_wx = np.array([np.sum(delta_x * tanh(w0[j] * t + b0[j])) for j in range(4)])
    grad_wv = np.array([np.sum(delta_v * tanh(w0[j] * t + b0[j])) for j in range(4)])

    grad_bx, grad_bv = np.sum(delta_x), np.sum(delta_v)

    grad_w0 = np.array([np.sum(t * (1 - (tanh(w0[j] * t + b0[j]))**2) * (wx[j] * delta_x + wv[j] * delta_v)) for j in range(4)])
    grad_b0 = np.array([np.sum((1 - (tanh(w0[j] * t + b0[j]))**2) * (wx[j] * delta_x + wv[j] * delta_v)) for j in range(4)])


    wx -= eta * grad_wx
    wv -= eta * grad_wv
    bx -= eta * grad_bx
    bv -= eta * grad_bv
    w0 -= eta * grad_w0
    b0 -= eta * grad_b0

    x_cap = np.sum(wx[j] * tanh(w0[j]*t + b0[j]) for j in range(4)) + bx #!!!
    v_cap = np.sum(wv[j] * tanh(w0[j]*t + b0[j]) for j in range(4)) + bv #!!!

    Loss_new = 1/len(t) * np.sum(((x_cap - x)**2 + (v_cap - v)**2)) # MSE
        

    Loss_log.append((epoch, Loss_new))
    
"""
plt.plot(
    [epoch for epoch, loss in Loss_log],
    [loss for epoch, loss in Loss_log]
)

plt.xlabel("epoch")
plt.ylabel("Loss")
plt.show()
"""
"""
print(Loss_log[-100:])
print(grad_w0)
print(grad_b0)
"""
#После обучения
"""
plt.plot(t, x_cap, label="NN")
plt.plot(t, x, label="эталон")
plt.legend()
plt.show()

plt.plot(t, v_cap, label="NN")
plt.plot(t, v, label="эталон")
plt.legend()
plt.show()
"""
# Теперь сравним на экстраполяции

t1 = np.linspace(0, 10*np.pi, 100)

x_cap = np.sum(wx[j] * tanh(w0[j]*t1 + b0[j]) for j in range(4)) + bx
v_cap = np.sum(wv[j] * tanh(w0[j]*t1 + b0[j]) for j in range(4)) + bv
x = np.cos(t1)
v = -np.sin(t1)
"""
plt.plot(t1, x_cap, label='NN')
plt.plot(t1, x, label='эталон')
plt.legend()
plt.show()
"""
# Коллапс происходит, из-за того что при больших t аргумент tanh -> +-inf
# А сам tanh - к +-1

# Конкретная обычная NN с данной архитектурой, 
# обученная на конечном диапазоне, 
# плохо экстраполирует физическую динамику 
# за пределы обучающего диапазона.

# результаты:

#   интерполяция — приближение неудовлетворительное/ограниченное;
#   энергия заметно отклоняется от E=0.5;
#   экстраполяция за 2π быстро деградирует;
#   при увеличении диапазона до 10π возникает нефизическое поведение


dvcap_dt = np.sum(wv[j] * w0[j] * (1 - (tanh(w0[j] * t1 + b0[j]))**2) for j in range(4))
r_t = dvcap_dt + x_cap

# Сравним 2 числа, r_t и 0, уменьшая лосс так, чтобы r_t был как можно ближе к 0
# Если r_t > 0, то уменьшаем веса, < 0 - увеличиваем

loss_phys = np.mean(r_t**2)

"""
plt.plot(t1, r_t)
plt.axhline(0)
plt.show()
"""

# Попробуем такой эксперимент :
#   1. L = L_data
#   2. L = L_data + lambda * L_phys, где lambda - коэфф соблюдения физ закона
#   3. L = L_phys

dLphys_dwx_j = 2/len(t1) * np.sum(r_t * tanh(w0[j]*t1+b0[j]) for j in range(4))
