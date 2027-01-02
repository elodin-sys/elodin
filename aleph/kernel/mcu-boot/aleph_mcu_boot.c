// SPDX-License-Identifier: GPL-2.0
/*
 * While this module is loaded, the Orin's pull-down on USB1 D+ is off.
 *
 * On the flight controller D+ is PB15 of the STM32H747. Its ROM bootloader
 * reads PB15 at reset and, if it is low, ignores every other interface,
 * including the UART that flash-mcu uses.
 */
#include <linux/io.h>
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/pm_runtime.h>

#define OTGPAD1_CTL1 0x035200c4 /* XUSB_PADCTL_USB2_BATTERY_CHRG_OTGPAD1_CTL1 */
#define USBOP_RPD_OVRD BIT(16)

static struct device *usb;
static void __iomem *ctl1;

static int __init mcu_boot_init(void)
{
	int err;

	usb = bus_find_device_by_name(&platform_bus_type, NULL, "3610000.usb");
	if (!usb)
		return -ENODEV;

	/* When the USB block sleeps, other logic controls the pull-downs. */
	err = pm_runtime_resume_and_get(usb);
	if (err)
		goto put_usb;

	ctl1 = ioremap(OTGPAD1_CTL1, 4);
	if (!ctl1) {
		err = -ENOMEM;
		goto put_pm;
	}
	writel(readl(ctl1) | USBOP_RPD_OVRD, ctl1);
	return 0;

put_pm:
	pm_runtime_put(usb);
put_usb:
	put_device(usb);
	return err;
}

static void __exit mcu_boot_exit(void)
{
	writel(readl(ctl1) & ~USBOP_RPD_OVRD, ctl1);
	iounmap(ctl1);
	pm_runtime_put(usb);
	put_device(usb);
}

module_init(mcu_boot_init);
module_exit(mcu_boot_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Lets the Orin reach the STM32H747 UART bootloader");
