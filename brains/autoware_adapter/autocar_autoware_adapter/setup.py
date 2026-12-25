from setuptools import find_packages, setup

package_name = "autocar_autoware_adapter"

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
    description="Brain B adapter, no Autoware fork (PR-09).",
    license="MIT",
    entry_points={"console_scripts": ["adapter_node = autocar_autoware_adapter.adapter_node:main"]},
)
