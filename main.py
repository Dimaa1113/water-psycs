import pygame
import numpy as np

# --- Константы ---
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
BACKGROUND_COLOR = (20, 20, 40) # Темно-синий
PARTICLE_COLOR = (100, 150, 255)
PARTICLE_RADIUS = 5
N_PARTICLES = 200

# --- Физические константы SPH ---
H = 20.0  # Радиус сглаживания
H2 = H * H
MASS = 1.0
REST_DENSITY = 1000.0 / (H*H) # Плотность покоя (адаптировано для 2D)
GAS_CONST = 2000.0  # Газовая постоянная для уравнения состояния
VISCOSITY = 250.0   # Коэффициент вязкости

# --- Функции сглаживающего ядра (Smoothing Kernels) ---
# Poly6 ядро для расчета плотности
POLY6 = 315.0 / (64.0 * np.pi * H**9)
# Spiky ядро (градиент) для сил давления (понадобится на след. шаге)
SPIKY_GRAD = -45.0 / (np.pi * H**6)
# Viscosity ядро (лапласиан) для сил вязкости (понадобится на след. шаге)
VISC_LAP = 45.0 / (np.pi * H**6)


# --- Класс для частиц ---
class Particle:
    def __init__(self, x, y, mass=MASS):
        self.position = np.array([x, y], dtype=float)
        self.velocity = np.zeros(2, dtype=float)
        self.acceleration = np.zeros(2, dtype=float)
        self.mass = mass
        self.density = 0.0
        self.pressure = 0.0
        self.forces = np.zeros(2, dtype=float)


# --- Функции SPH ---
def calculate_density_pressure(particles):
    for pi in particles:
        pi.density = 0.0
        for pj in particles:
            r_vec = pi.position - pj.position
            r2 = np.dot(r_vec, r_vec)

            if r2 < H2:
                pi.density += pi.mass * POLY6 * (H2 - r2)**3

        pi.pressure = GAS_CONST * (pi.density - REST_DENSITY)

def calculate_forces(particles):
    for pi in particles:
        f_pressure = np.zeros(2, dtype=float)
        f_viscosity = np.zeros(2, dtype=float)

        for pj in particles:
            if pi is pj:
                continue

            r_vec = pi.position - pj.position
            r_len = np.linalg.norm(r_vec)

            # Добавляем проверку r_len > 0, чтобы избежать деления на ноль
            if r_len > 1e-6 and r_len < H:
                # Сила давления
                # F_p = - sum_j m_j * (P_i + P_j) / (2 * rho_j) * grad(W_ij)
                pressure_term = (pi.pressure + pj.pressure) / (2.0 * pj.density)
                f_pressure += -pj.mass * pressure_term * SPIKY_GRAD * (H - r_len)**2 * (r_vec / r_len)

                # Сила вязкости
                # F_v = mu * sum_j m_j * (v_j - v_i) / rho_j * laplacian(W_ij)
                v_diff = pj.velocity - pi.velocity
                f_viscosity += VISCOSITY * pj.mass * (v_diff / pj.density) * VISC_LAP * (H - r_len)

        # Сила гравитации
        f_gravity = np.array([0.0, 9.81 * 100 * pi.density]) # Умножаем на плотность для плавучести

        pi.forces = f_pressure + f_viscosity + f_gravity

def integrate(particles, dt):
    for p in particles:
        # F = ma -> a = F/m. В SPH, мы используем плотность вместо массы.
        if p.density > 0:
            p.acceleration = p.forces / p.density
        else:
            p.acceleration = np.zeros(2, dtype=float)

        # Интегрирование методом Эйлера
        p.velocity += p.acceleration * dt
        p.position += p.velocity * dt

        # Обработка столкновений с границами
        damping = -0.75
        if p.position[0] < PARTICLE_RADIUS:
            p.position[0] = PARTICLE_RADIUS
            p.velocity[0] *= damping

        if p.position[0] > SCREEN_WIDTH - PARTICLE_RADIUS:
            p.position[0] = SCREEN_WIDTH - PARTICLE_RADIUS
            p.velocity[0] *= damping

        if p.position[1] < PARTICLE_RADIUS:
            p.position[1] = PARTICLE_RADIUS
            p.velocity[1] *= damping

        if p.position[1] > SCREEN_HEIGHT - PARTICLE_RADIUS:
            p.position[1] = SCREEN_HEIGHT - PARTICLE_RADIUS
            p.velocity[1] *= damping


# --- Основная функция ---
def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("2D Water Physics Engine")
    clock = pygame.time.Clock()

    dt = 0.016 # Шаг по времени, ~60 FPS

    particles = []
    # Создадим N_PARTICLES частиц в прямоугольной области
    for _ in range(N_PARTICLES):
        x = np.random.uniform(PARTICLE_RADIUS, SCREEN_WIDTH / 2)
        y = np.random.uniform(PARTICLE_RADIUS, SCREEN_HEIGHT / 2)
        particles.append(Particle(x, y))


    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: # Левая кнопка мыши
                    x, y = event.pos
                    particles.append(Particle(x, y))


        # --- Логика симуляции ---
        calculate_density_pressure(particles)
        calculate_forces(particles)
        integrate(particles, dt)

        # --- Отрисовка ---
        screen.fill(BACKGROUND_COLOR)

        for p in particles:
            # Визуализация давления: от синего (низкое) к красному (высокое)
            # Нормализуем давление и ограничиваем его в диапазоне [0, 1]
            pressure_value = p.pressure / (GAS_CONST * REST_DENSITY * 0.5)
            pressure_ratio = max(0.0, min(pressure_value, 1.0))

            color = (
                int(255 * pressure_ratio),      # Red component
                100,                            # Green component
                int(255 * (1 - pressure_ratio)) # Blue component
            )
            pygame.draw.circle(screen, color, p.position.astype(int), PARTICLE_RADIUS)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()
