"""Copy a converted Core ML model folder to the app on the USB-connected iPhone.

Usage:
    python3 scripts/coreml/push_coreml.py out/d1-2B-192 [NAME]

The folder lands in the app's Application Support/CoreML/NAME (NAME defaults to the folder name), where the
settings screen "Neural Engine（Core ML）の計測" finds it. Compiled .mlmodelc folders are not copied: the app
compiles each package on the device the first time.
"""
import asyncio
import os
import sys

from pymobiledevice3.lockdown import create_using_usbmux
from pymobiledevice3.services.house_arrest import HouseArrestService

BUNDLE = "jp.localai.iphone-server"


async def main(local, name):
    lockdown = await create_using_usbmux()
    afc = await HouseArrestService.create(lockdown, BUNDLE, documents_only=False)
    try:
        remote_root = f"/Library/Application Support/CoreML/{name}"
        for directory, _, files in os.walk(local):
            if ".mlmodelc" in directory:
                continue
            relative = os.path.relpath(directory, local)
            remote = remote_root if relative == "." else f"{remote_root}/{relative}"
            await afc.makedirs(remote)
            for file in files:
                await afc.push(os.path.join(directory, file), f"{remote}/{file}", progress_bar=False)
                print(f"{remote}/{file}", flush=True)
    finally:
        await afc.close()
        await lockdown.close()


if __name__ == "__main__":
    folder = sys.argv[1].rstrip("/")
    asyncio.run(main(folder, sys.argv[2] if len(sys.argv) > 2 else os.path.basename(folder)))
