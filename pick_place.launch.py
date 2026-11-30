rm -f /home/er/pick_place.launch.py
cat << 'EOF' > /home/er/pick_place.launch.py
import glob
import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node


def generate_launch_description():
    urdf_defecto = (
        '/home/er/colcon_ws/install/mycobot_description/share/'
        'mycobot_description/urdf/mycobot_280_pi/mycobot_280_pi.urdf'
    )
    if os.path.exists(urdf_defecto):
        urdf_path = urdf_defecto
    else:
        candidatos = glob.glob(
            '/home/er/colcon_ws/install/mycobot_description/**/*280*.urdf',
            recursive=True,
        )
        urdf_path = candidatos[0]

    with open(urdf_path, 'r', encoding='utf-8') as infp:
        robot_desc = infp.read()

    driver_node = Node(
        package='mycobot_280pi',
        executable='listen_real_service',
        name='mycobot_driver',
        parameters=[{'port': '/dev/ttyAMA0', 'baud': 1000000}],
        output='screen',
    )

    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[{'robot_description': robot_desc}],
        output='screen',
    )

    control_node = TimerAction(
        period=2.0,
        actions=[
            ExecuteProcess(
                cmd=['python3', '/home/er/cinta_ros2_node.py'],
                cwd='/home/er',
                output='screen',
            )
        ],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', '/home/er/mycobot.rviz'],
        output='screen',
    )

    return LaunchDescription([driver_node, rsp_node, control_node, rviz_node])
EOF