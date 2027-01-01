from setuptools import find_packages, setup

package_name = "autocar_vehicle_interface"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Aiman Hazim",
    maintainer_email="277709120+a-haz@users.noreply.github.com",
    description="Ackermann interface: bicycle | isaac | vesc | dbw.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sim_driver_node = autocar_vehicle_interface.sim_driver_node:main",
            "sim_gnss_node = autocar_vehicle_interface.sim_gnss_node:main",
            "sim_imu_node = autocar_vehicle_interface.sim_imu_node:main",
            "sim_twin_node = autocar_vehicle_interface.sim_twin_node:main",
        ]
    },
)
