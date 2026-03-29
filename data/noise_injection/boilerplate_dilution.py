"""
boilerplate_dilution.py — replace selected documents with web boilerplate.

Categories: legal notices, cookie consent banners, navigation menus, footer text.
These are informationally empty but syntactically coherent — they dilute
the signal-to-noise ratio without introducing factual errors directly.
"""
from .pipeline import BaseNoiseInjector
from .registry import register

_BOILERPLATE_TEMPLATES = {
    "legal_notice": [
        "© {year} {company}. All rights reserved. Reproduction in whole or in part without written permission is prohibited. Privacy Policy | Terms of Service | Contact Us",
        "This website and its content is copyright of {company} - © {company} {year}. All rights reserved. Any redistribution or reproduction of part or all of the contents in any form is prohibited.",
        "DISCLAIMER: The information contained in this website is for general information purposes only. The information is provided by {company} and while we endeavour to keep the information up to date and correct, we make no representations or warranties of any kind.",
    ],
    "cookie_consent": [
        "We use cookies to enhance your browsing experience, serve personalized ads or content, and analyze our traffic. By clicking 'Accept All', you consent to our use of cookies. Cookie Policy | Manage Preferences",
        "This site uses cookies. By continuing to browse the site you are agreeing to our use of cookies. Find out more here.",
        "We value your privacy. We and our partners store and/or access information on a device, such as cookies and process personal data. You may accept or manage your choices by clicking below.",
    ],
    "nav_menu": [
        "Home | About | Services | Products | Blog | Contact | FAQ | Privacy Policy | Terms",
        "Skip to content | Main Menu | Search | Cart (0) | Login | Register | Help Center",
        "Navigation: Home > Categories > Products > {category} | Breadcrumb | Sort by: Relevance | Price | Rating",
    ],
    "footer_text": [
        "Follow us on: Facebook | Twitter | Instagram | LinkedIn | YouTube | Pinterest. Subscribe to our newsletter for the latest updates.",
        "Registered office: {address}. Company registration number: {number}. VAT number: {vat}.",
        "Customer Service: Mon-Fri 9am-5pm EST. Tel: {phone}. Email: support@{domain}. Live Chat Available.",
    ],
}

_PLACEHOLDERS = {
    "{year}": "2024",
    "{company}": "Example Corp Inc.",
    "{category}": "Electronics",
    "{address}": "123 Main Street, Anytown, ST 00000",
    "{number}": "12345678",
    "{vat}": "GB123456789",
    "{phone}": "1-800-555-0100",
    "{domain}": "example.com",
}


def _fill(template: str) -> str:
    for placeholder, value in _PLACEHOLDERS.items():
        template = template.replace(placeholder, value)
    return template


@register("boilerplate_dilution")
class BoilerplateDilutionInjector(BaseNoiseInjector):
    def __init__(self, config: dict):
        super().__init__(config)
        self.categories: list[str] = config.get(
            "boilerplate_categories",
            ["legal_notice", "cookie_consent", "nav_menu", "footer_text"],
        )
        # Pre-build flat list of templates
        self._templates: list[str] = []
        for cat in self.categories:
            self._templates.extend(_BOILERPLATE_TEMPLATES.get(cat, []))

    def inject(self, text: str) -> tuple[str, bool]:
        if not self._templates:
            return text, False
        boilerplate = _fill(self.rng.choice(self._templates))
        return boilerplate, True
