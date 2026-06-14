import numpy as np
import matplotlib.pyplot as plt

# Базовые функции активации
def hardlim(x): return np.where(np.array(x) >= 0, 1, 0)
def purelin(x): return x
def logsig(x): return 1.0 / (1.0 + np.exp(-np.array(x, dtype=float)))
def tansig(x): return np.tanh(x)

# Модель нейрона
def neuron_two_inputs(W, b, p):
    return hardlim(np.dot(W, np.array(p)) + b)

# Задания 

def task1():
    n = np.arange(-5, 5.1, 0.1)
    plt.figure(figsize=(10, 8))
    # Строю графики, чтобы увидеть работу активаций
    plt.subplot(2, 2, 1); plt.plot(n, hardlim(n), 'r'); plt.title('hardlim'); plt.grid(True)
    plt.subplot(2, 2, 2); plt.plot(n, purelin(n), 'g'); plt.title('purelin'); plt.grid(True)
    plt.subplot(2, 2, 3); plt.plot(n, logsig(n), 'b'); plt.title('logsig'); plt.grid(True)
    plt.subplot(2, 2, 4); plt.plot(n, tansig(n), 'm'); plt.title('tansig'); plt.grid(True)
    plt.tight_layout(); plt.show()

def task2():
    # Подобрал параметры для инверсии
    W, b = -1.0, 0.5
    print("Задание 2: Инвертор. При p=0 -> 1, при p=1 -> 0")
    for p in [0, 1]:
        print(f"p = {p} -> a = {hardlim(p * W + b)}")

def task3():
    # Жестко задал веса для логики
    P = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
    W_and, b_and = np.array([1.0, 1.0]), -1.5
    W_or, b_or = np.array([1.0, 1.0]), -0.5
    
    print("Задание 3: И (AND) и ИЛИ (OR)")
    for i in range(P.shape[1]):
        print(f"Вход {P[:, i]} -> И: {neuron_two_inputs(W_and, b_and, P[:, i])}, ИЛИ: {neuron_two_inputs(W_or, b_or, P[:, i])}")

def task4_variant12():
    W, b = np.array([1.0, -1.0]), 0.0
    P = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
    print("Задание 4: Вариант 12. Разделяю классы {00,11} и {01,10}")
    for i in range(P.shape[1]):
        print(f"{P[:, i]} -> {neuron_two_inputs(W, b, P[:, i])}")

def perceptron_train(P, T, lr=0.1, epochs=50):
    W, b = np.random.uniform(-1, 1, size=2), np.random.uniform(-1, 1)
    for _ in range(epochs):
        for p, t in zip(P, T):
            e = t - neuron_two_inputs(W, b, p)
            W += lr * e * p
            b += lr * e
    return W, b

def task5():
    P = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    T_and, T_or = np.array([0, 0, 0, 1]), np.array([0, 1, 1, 1])
    W_and, b_and = perceptron_train(P, T_and)
    print(f"Задание 5: Обучил AND, веса: {W_and}, смещение: {b_and}")

def task6_variant12():
    # Обучаю персептрон на точках 12 варианта
    P = np.array([[0, 1, -1], [-1, 0, 1]])
    T = np.array([0, 0, 1])
    W, b = perceptron_train(P.T, T, epochs=100)
    
    # Рисую результат
    plt.scatter(P[0, T==0], P[1, T==0], c='red', label='Класс 2')
    plt.scatter(P[0, T==1], P[1, T==1], c='blue', label='Класс 1')
    x = np.linspace(-2, 2, 100)
    plt.plot(x, -(W[0]*x + b)/W[1], 'k-')
    plt.title('Задание 6: Граница классификации'); plt.legend(); plt.show()

# Создал меню для удобства проверки
def main():
    while True:
        choice = input("\nВыберите номер задания (1-6) или 0 для выхода: ")
        if choice == '1': task1()
        elif choice == '2': task2()
        elif choice == '3': task3()
        elif choice == '4': task4_variant12()
        elif choice == '5': task5()
        elif choice == '6': task6_variant12()
        elif choice == '0': break

if __name__ == "__main__":
    main()

