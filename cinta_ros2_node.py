rm -f /home/er/cinta_ros2_node.py
cat << 'EOF' > /home/er/cinta_ros2_node.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import os
import threading
import time
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from sensor_msgs.msg import JointState
from mycobot_interfaces.srv import SetAngles, GripperStatus
from huskylib import HuskyLensLibrary


class CintaPickPlaceNode(Node):
    def __init__(self):
        super().__init__('cinta_pick_place_node')

        # Parametros de hardware y vision
        self.RUTA_CALIB = '/home/er/homografia_calib.json'
        self.PUERTO_HUSKY = '/dev/ttyAMA1'
        self.BAUD_HUSKY = 9600
        self.ID_OBJETIVO = 1

        # Filtros de deteccion y estabilidad (20 Hz -> 3 frames = 0.15 s)
        self.MIN_ANCHO = 15
        self.MIN_ALTO = 15
        self.FRAMES_ESTABLES = 3

        # Parametros cinematicos y temporizacion UART (/dev/ttyAMA0 a 1 Mbps)
        self.VELOCIDAD = 55
        self.PAUSA_MOV = 0.65
        self.PAUSA_CIERRE = 1.00
        self.PAUSA_SUBIDA = 1.10

        self.OFFSET_BAJADA_DEG = 0.0
        self.ELEVACION_POST_DEG = 22.0
        self.ANGULO_34_DEG = 0.0
        self.ANGULO_35_DEG = 0.0

        self.POS_ORIGEN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.POS_GIRO = [-57.3, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.POS_DESCARGA = [-57.3, -45.0, -35.0, 0.0, 0.0, 0.0]

        # Estado interno
        self.ejecutando_rutina = False
        self.contador_estable = 0
        self.ultimo_xy = None
        self.angulos_actuales = list(self.POS_ORIGEN)

        # Publicadores ROS 2 (telemetria + gemelo digital RViz2)
        self.vision_pub = self.create_publisher(Point, '/huskylens/target_pos', 1)
        self.pose_mm_pub = self.create_publisher(Point, '/target_pose_mm', 1)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.nombres_joints = [
            'joint2_to_joint1',
            'joint3_to_joint2',
            'joint4_to_joint3',
            'joint5_to_joint4',
            'joint6_to_joint5',
            'joint6output_to_joint6',
        ]

        # Clientes de servicio del driver mycobot_280pi
        self.angles_cli = self.create_client(SetAngles, '/set_angles')
        self.gripper_cli = self.create_client(GripperStatus, '/set_gripper')

        self.get_logger().info('Esperando servicios /set_angles y /set_gripper...')
        while not self.angles_cli.wait_for_service(timeout_sec=1.0):
            pass
        while not self.gripper_cli.wait_for_service(timeout_sec=1.0):
            pass

        # Cargar calibracion Ridge (3 variables: x, y, s)
        self.calib = self.cargar_calibracion()
        self.coef = np.array(self.calib['coef'], dtype=np.float64)
        tipo_modelo = self.calib.get('tipo_modelo', 'lineal')
        rmse = self.calib.get('rmse_deg', 0.0)
        puntos = self.calib.get('puntos', 0)
        self.get_logger().info(f'Calibracion cargada (RMSE: {rmse:.2f}°, puntos: {puntos})')

        # Conectar camara HuskyLens
        self.husky = HuskyLensLibrary("SERIAL", self.PUERTO_HUSKY, self.BAUD_HUSKY)
        time.sleep(0.2)

        # Inicializar postura de reposo y abrir pinza
        self.mover_pinza_init(abrir=True)
        time.sleep(0.5)
        self.mover_brazo_init(self.POS_ORIGEN, velocidad=45)
        time.sleep(1.0)

        self.get_logger().info(
            f'Listo en POS_ORIGEN (0.0) | Modelo: {tipo_modelo} | Vigilando rueda ID {self.ID_OBJETIVO}...'
        )

        # Bucle principal a 20 Hz (0.05 s)
        self.timer = self.create_timer(0.05, self.ciclo_vision)

    def cargar_calibracion(self):
        if not os.path.exists(self.RUTA_CALIB):
            raise FileNotFoundError(
                f'No existe {self.RUTA_CALIB}. Ejecuta primero: python3 /home/er/autocalibrar_homografia.py'
            )
        with open(self.RUTA_CALIB, 'r', encoding='utf-8') as f:
            return json.load(f)

    def limpiar_buffer_husky(self):
        try:
            if hasattr(self.husky, 'huskylensSer') and self.husky.huskylensSer is not None:
                self.husky.huskylensSer.reset_input_buffer()
        except Exception:
            pass

    def publicar_joint_states(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.nombres_joints
        msg.position = [math.radians(float(a)) for a in self.angulos_actuales]
        self.joint_pub.publish(msg)

    def calcular_j6(self, j1_deg):
        return round(float(j1_deg), 2)

    def pixel_a_angulos(self, x, y, w, h):
        s = float(w * h)
        tipo = self.calib.get('tipo_modelo', 'lineal')

        if tipo == 'lineal_xy':
            vec = np.array([1.0, float(x), float(y)], dtype=np.float64)
        elif tipo == 'lineal':
            vec = np.array([1.0, float(x), float(y), s], dtype=np.float64)
        else:
            vec = np.array(
                [1.0, float(x), float(y), s, float(x) ** 2, float(x) * float(y), float(y) ** 2],
                dtype=np.float64,
            )

        j1, j2, j3 = vec @ self.coef
        j2 += self.OFFSET_BAJADA_DEG
        j3 -= self.OFFSET_BAJADA_DEG * 0.3

        # Barrera de seguridad articular (bloquea fuera de alcance y protege mesa)
        if not (-35.0 <= j1 <= 45.0 and -88.0 <= j2 <= -38.0 and -65.0 <= j3 <= -10.0):
            return None

        j1_r = round(float(j1), 2)
        j6_r = self.calcular_j6(j1_r)

        return [
            j1_r,
            round(float(j2), 2),
            round(float(j3), 2),
            self.ANGULO_34_DEG,
            self.ANGULO_35_DEG,
            j6_r,
        ]

    def _crear_req(self, grados, velocidad):
        req = SetAngles.Request()
        req.joint_1, req.joint_2, req.joint_3, req.joint_4, req.joint_5, req.joint_6 = [
            float(a) for a in grados
        ]
        req.speed = int(velocidad if velocidad is not None else self.VELOCIDAD)
        return req

    def mover_brazo_init(self, grados, velocidad=None):
        self.angulos_actuales = [float(a) for a in grados]
        self.publicar_joint_states()
        fut = self.angles_cli.call_async(self._crear_req(grados, velocidad))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=1.5)

    def mover_pinza_init(self, abrir: bool):
        req = GripperStatus.Request()
        req.status = abrir
        fut = self.gripper_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=1.5)

    def mover_angulos_sync(self, grados, velocidad=None):
        self.angulos_actuales = [float(a) for a in grados]
        self.publicar_joint_states()
        fut = self.angles_cli.call_async(self._crear_req(grados, velocidad))
        inicio = time.time()
        while not fut.done() and (time.time() - inicio) < 1.0:
            time.sleep(0.01)

    def mover_pinza_sync(self, abrir: bool):
        req = GripperStatus.Request()
        req.status = abrir
        fut = self.gripper_cli.call_async(req)
        inicio = time.time()
        while not fut.done() and (time.time() - inicio) < 1.0:
            time.sleep(0.01)

    def ciclo_vision(self):
        # Mantener vivo el gemelo digital en RViz2 continuamente
        self.publicar_joint_states()

        if self.ejecutando_rutina:
            return

        try:
            bloques = self.husky.blocks()
        except Exception:
            bloques = []

        if not bloques:
            self.contador_estable = 0
            self.ultimo_xy = None
            return

        lista = bloques if isinstance(bloques, list) else [bloques]
        validos = [b for b in lista if hasattr(b, 'ID') and b.ID == self.ID_OBJETIVO]

        if not validos:
            self.contador_estable = 0
            self.ultimo_xy = None
            return

        # Seleccionar el bloque ID 1 de mayor area para evitar ruido de fondo
        b = max(validos, key=lambda item: item.width * item.height)

        punto = Point()
        punto.x = float(b.x)
        punto.y = float(b.y)
        punto.z = float(b.ID)
        self.vision_pub.publish(punto)

        if b.width < self.MIN_ANCHO or b.height < self.MIN_ALTO:
            self.contador_estable = 0
            return

        angulos_agarre = self.pixel_a_angulos(b.x, b.y, b.width, b.height)
        if angulos_agarre is None:
            self.contador_estable = 0
            self.get_logger().warn(
                f'Objeto en ({b.x},{b.y})px fuera de rango articular seguro (bloqueado).',
                throttle_duration_sec=1.5,
            )
            return

        # Publicar estimacion espacial en milimetros aproximados
        pose_mm = Point()
        radio_mm = 195.0 * math.cos(math.radians(abs(angulos_agarre[1] + 55.0)))
        pose_mm.x = round(radio_mm * math.cos(math.radians(angulos_agarre[0])), 1)
        pose_mm.y = round(radio_mm * math.sin(math.radians(angulos_agarre[0])), 1)
        pose_mm.z = 25.0
        self.pose_mm_pub.publish(pose_mm)

        # Filtro de estabilidad (+/- 5 px)
        if self.ultimo_xy and abs(b.x - self.ultimo_xy[0]) <= 5 and abs(b.y - self.ultimo_xy[1]) <= 5:
            self.contador_estable += 1
        else:
            self.contador_estable = 1
            self.ultimo_xy = (b.x, b.y)

        if self.contador_estable >= self.FRAMES_ESTABLES:
            self.contador_estable = 0
            self.ultimo_xy = None
            self.get_logger().info(
                f'Rueda ID {self.ID_OBJETIVO} en ({b.x},{b.y})px -> '
                f'J1={angulos_agarre[0]}°, J2={angulos_agarre[1]}°, J3={angulos_agarre[2]}°, J6={angulos_agarre[5]}°'
            )
            self.ejecutando_rutina = True
            threading.Thread(
                target=self.ejecutar_pick_and_place,
                args=(angulos_agarre,),
                daemon=True,
            ).start()

    def ejecutar_pick_and_place(self, pos_agarre):
        j1_obj, j2_obj, j3_obj, j4_obj, j5_obj, j6_obj = pos_agarre

        pos_girar_arriba = [j1_obj, 0.0, 0.0, j4_obj, j5_obj, j6_obj]
        j2_subida = round(min(0.0, j2_obj + self.ELEVACION_POST_DEG), 2)
        j3_subida = round(min(0.0, j3_obj + 3.0), 2)
        pos_subida_alta = [j1_obj, j2_subida, j3_subida, j4_obj, j5_obj, j6_obj]
        pos_giro_alto = [self.POS_GIRO[0], j2_subida, j3_subida, j4_obj, j5_obj, j6_obj]

        try:
            self.mover_angulos_sync(pos_girar_arriba)
            time.sleep(self.PAUSA_MOV)

            self.mover_angulos_sync(pos_agarre)
            time.sleep(self.PAUSA_MOV + 0.15)

            self.mover_pinza_sync(abrir=False)
            time.sleep(self.PAUSA_CIERRE)

            self.mover_angulos_sync(pos_subida_alta, velocidad=65)
            time.sleep(self.PAUSA_SUBIDA)

            self.mover_angulos_sync(pos_giro_alto)
            time.sleep(self.PAUSA_MOV + 0.15)

            self.mover_angulos_sync(self.POS_DESCARGA)
            time.sleep(self.PAUSA_MOV + 0.15)

            self.mover_pinza_sync(abrir=True)
            time.sleep(self.PAUSA_MOV)

            self.mover_angulos_sync(self.POS_ORIGEN)
            time.sleep(self.PAUSA_MOV)

            self.get_logger().info('Rueda retirada sin arrastre. En POS_ORIGEN (0.0)...')
        finally:
            self.limpiar_buffer_husky()
            self.contador_estable = 0
            self.ultimo_xy = None
            self.ejecutando_rutina = False


def main(args=None):
    rclpy.init(args=args)
    nodo = CintaPickPlaceNode()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        nodo.get_logger().info('Nodo detenido por el usuario.')
    finally:
        nodo.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
EOF
chmod +x /home/er/cinta_ros2_node.py