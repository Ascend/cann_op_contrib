from setuptools import Distribution, find_packages, setup


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(
    name="fused-qk-rope-cache-ascendc",
    version="0.1.0",
    packages=find_packages(),
    package_data={"fused_qk_rope_cache_ascendc": ["lib/*.so"]},
    distclass=BinaryDistribution,
    python_requires=">=3.8",
)
