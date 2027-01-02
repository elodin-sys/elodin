use core::mem::MaybeUninit;
use hal::{
    clocks, pac,
    usb_otg::{Usb1, UsbBus},
};
use usb_device::bus::UsbBusAllocator;
use usb_device::{
    device::{UsbDeviceBuilder, UsbVidPid},
    prelude::UsbDevice,
};
use usbd_serial::SerialPort;

static mut EP_MEMORY: MaybeUninit<[u32; 1024]> = MaybeUninit::uninit();

pub struct UsbSerial<'a> {
    serial: SerialPort<'a, UsbBus<Usb1>, [u8; 128], [u8; 1024]>,
    device: UsbDevice<'a, UsbBus<Usb1>>,
}

pub fn usb_bus(
    otg_hs: pac::OTG1_HS_GLOBAL,
    otg_hs_dev: pac::OTG1_HS_DEVICE,
    otg1_hs_pwclk: pac::OTG1_HS_PWRCLK,
    clocks: &clocks::Clocks,
) -> UsbBusAllocator<UsbBus<Usb1>> {
    // Initialise EP_MEMORY to zero
    unsafe {
        let buf: &mut [MaybeUninit<u32>; 1024] =
            &mut *(core::ptr::addr_of_mut!(EP_MEMORY) as *mut _);
        for value in buf.iter_mut() {
            value.as_mut_ptr().write(0);
        }
    }
    // Create USB bus allocator using full-speed peripheral
    UsbBus::new(
        Usb1::new(otg_hs, otg_hs_dev, otg1_hs_pwclk, clocks.hclk()),
        #[allow(static_mut_refs)]
        unsafe {
            EP_MEMORY.assume_init_mut()
        },
    )
}

impl<'a> UsbSerial<'a> {
    pub fn new(usb_bus: &'a UsbBusAllocator<UsbBus<Usb1>>) -> Self {
        // Create serial port device
        let serial = SerialPort::new_with_store(usb_bus, [0; 128], [0; 1024]);
        defmt::info!("created serial port");

        // Create USB device with VID/PID identifying as a CDC ACM serial port
        let device = UsbDeviceBuilder::new(usb_bus, UsbVidPid(0x16c0, 0x27dd))
            .manufacturer("Elodin")
            .product("Aleph Flight Controller")
            .device_class(usbd_serial::USB_CLASS_CDC)
            .build();
        defmt::info!("created usb device");
        Self { serial, device }
    }

    /// A program on the Orin has the port open.
    pub fn is_open(&self) -> bool {
        self.serial.dtr()
    }

    pub fn poll(&mut self) -> bool {
        self.device.poll(&mut [&mut self.serial])
    }

    pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, usb_device::UsbError> {
        self.serial.read(buf)
    }

    pub fn write(&mut self, buf: &[u8]) -> Result<usize, usb_device::UsbError> {
        self.serial.write(buf)
    }

    pub fn flush(&mut self) -> Result<(), usb_device::UsbError> {
        self.serial.flush()
    }
}
