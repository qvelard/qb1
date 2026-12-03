"""Bridge between ROS 2 and the quadruped's high-level interface.

- ``cmd_vel`` (geometry_msgs/Twist) -> velocity set-points, re-sent at ``rate_hz`` and zeroed after
  ``cmd_vel_timeout_s`` without a message;
- robot state -> ``odom`` (nav_msgs/Odometry), ``imu`` (sensor_msgs/Imu) and the ``odom -> base_link``
  transform (optional);
- ``stand_up``, ``sit_down``, ``emergency_stop`` (std_srvs/Trigger).
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from qb1.robots.quadruped.client import ClientConfig, HighLevelClient


class BridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("qb1_bridge")
        p = {
            name: self.declare_parameter(name, default).value
            for name, default in (
                ("robot_ip", "192.168.234.1"),
                ("send_port", 8081),
                ("recv_port", 8080),
                ("max_forward_speed", 1.0),
                ("max_lateral_speed", 0.5),
                ("max_yaw_rate", 1.5),
                ("rate_hz", 50.0),
                ("cmd_vel_timeout_s", 0.5),
                ("odom_frame", "odom"),
                ("base_frame", "base_link"),
                ("publish_odom_tf", True),
                ("request_control", True),
            )
        }
        self.p = p
        self.client = HighLevelClient(
            ClientConfig(
                robot_ip=p["robot_ip"],
                send_port=p["send_port"],
                recv_port=p["recv_port"],
                max_forward_speed=p["max_forward_speed"],
                max_lateral_speed=p["max_lateral_speed"],
                max_yaw_rate=p["max_yaw_rate"],
            )
        )
        self.client.start()
        if not self.client.wait_for_connection(timeout=5.0):
            self.get_logger().warning(f"no state from {p['robot_ip']} yet; continuing")
        if p["request_control"]:
            self.client.request_control()

        self._cmd = (0.0, 0.0, 0.0)
        self._last_cmd = self.get_clock().now()
        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 10)
        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.imu_pub = self.create_publisher(Imu, "imu", 10)
        self.tf = TransformBroadcaster(self) if p["publish_odom_tf"] else None
        for name, fn in (
            ("stand_up", self.client.stand_up),
            ("sit_down", self.client.sit_down),
            ("emergency_stop", self.client.emergency_stop),
        ):
            self.create_service(Trigger, name, self._trigger(fn))
        self.create_timer(1.0 / p["rate_hz"], self._tick)

    def _trigger(self, fn):  # type: ignore[no-untyped-def]
        def handler(_req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
            fn()
            resp.success = True
            return resp

        return handler

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._cmd = (msg.linear.x, msg.linear.y, msg.angular.z)
        self._last_cmd = self.get_clock().now()

    def _tick(self) -> None:
        now = self.get_clock().now()
        if (now - self._last_cmd).nanoseconds * 1e-9 > self.p["cmd_vel_timeout_s"]:
            self._cmd = (0.0, 0.0, 0.0)
        self.client.set_velocity(*self._cmd)

        s = self.client.state()
        stamp = now.to_msg()
        w, x, y, z = (float(v) for v in s.quat_wxyz)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.p["odom_frame"]
        odom.child_frame_id = self.p["base_frame"]
        pos = odom.pose.pose.position
        pos.x, pos.y, pos.z = (float(v) for v in s.position)
        q = odom.pose.pose.orientation
        q.w, q.x, q.y, q.z = w, x, y, z
        lin, ang = odom.twist.twist.linear, odom.twist.twist.angular
        lin.x, lin.y, lin.z = (float(v) for v in s.lin_vel_body)
        ang.x, ang.y, ang.z = (float(v) for v in s.ang_vel_body)
        self.odom_pub.publish(odom)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.p["base_frame"]
        imu.orientation = odom.pose.pose.orientation
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (float(v) for v in s.gyro)
        acc = imu.linear_acceleration
        acc.x, acc.y, acc.z = (float(v) for v in s.acc)
        self.imu_pub.publish(imu)

        if self.tf is not None:
            t = TransformStamped()
            t.header = odom.header
            t.child_frame_id = odom.child_frame_id
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (
                pos.x,
                pos.y,
                pos.z,
            )
            t.transform.rotation = odom.pose.pose.orientation
            self.tf.sendTransform(t)

    def destroy_node(self) -> None:
        self.client.set_velocity(0.0, 0.0, 0.0)
        self.client.stop()
        super().destroy_node()


def main() -> None:
    rclpy.init()
    node = BridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
